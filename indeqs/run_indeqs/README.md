# INDEQS `run_indeqs/` entry scripts

This directory contains small bash wrappers that launch the main INDEQS / GCDE training script (`Run_cde.py` via `uv run`) for the different experiments.

The key arguments you will most often want to change are:

- `--graph_data`: path to a `.npz` file containing the graph adjacency information.
- `--g_type`: **inner informedness** – how the *inner* dynamics use graph information.
- `--outer_g_type`: **outer informedness** – how the *outer* graph operator uses the adjacency.

The command-line flags always override what is written in the corresponding config files in `./configs` under `[model]` (`g_type = ...`, `outer_g_type = ...`).

---

## Scripts overview

### `run_advection_simulation_prediction.sh`

Advection simulation experiment with different spatial resolutions / numbers of nodes.  
The script defines a list of experiment variants and then loops over them:

```bash
readarray -t run_variations <<'EOF_INNER'
rtg agc 64 1 standard_conv None
EOF_INNER
```

For each line, the script reads:

- `outer` – passed as `--outer_g_type`
- `inner` – passed as `--g_type`
- `num_nodes` – base number of nodes in the coarse grid
- `spatial_res_k` – upsampling factor for the fine grid
- `predictor` – passed as `--predictor_type`
- `field` – passed as `--decoder_field`

The main call inside the loop is:

- Config file: `configs/advection_simulation.conf`
- Dataset: `datasets/spatial_res_exp/n${num_nodes}_k${spatial_res_k}_T24_sim_data/n${num_nodes}_k${spatial_res_k}_T24_sim_data.npz`
- Graph adjacency (`--graph_data`): `datasets/spatial_res_exp/n${num_nodes}_k${spatial_res_k}_T24_sim_data/adjacency_original.npz`
- Dataset name: `advection_simulation_prediction`
- Graph informedness flags:
  - `--g_type "$inner"`	(inner informedness, currently `agc`)
  - `--outer_g_type "$outer"`	(outer informedness, currently `rtg`)

To change the graph or informedness type for this experiment, edit these flags inside `run_advection_simulation_prediction.sh`.


### `run_river_discharge_prediction.sh`

River discharge prediction on the Weser runoff dataset.

- Config file: `configs/runoff_weser.conf`
- Dataset: `datasets/runoff_weser/ts_weser_runoff_daily.npz`
- Graph adjacency (`--graph_data`): `datasets/runoff_weser/runoff_weser_adj.npz`
- Dataset name: `water_discharge_prediction`
- Graph informedness flags in the script:
  - `--g_type agc`	(inner informedness; overrides `g_type = "rtg"` in the config)
  - `--outer_g_type rtg`	(outer informedness)
- Predictor / decoder:
  - `--predictor_type standard_conv`
  - `--decoder_field None`

Again, edit these flags in `run_river_discharge_prediction.sh` if you want to swap the adjacency or informedness mode.

### `run_traffic_prediction.sh`

Traffic forecasting on the PEMS08 dataset.

- Config file: `configs/traffic_pems08.conf`
- Dataset: `datasets/PEMS08/PEMS08_data.npz`
- Graph adjacency (`--graph_data`): `datasets/PEMS08/PEMS08_adj.npz`
- Dataset name: `traffic_prediction`
- Graph informedness flags in the script:
  - `--g_type agc`	(inner informedness)
  - `--outer_g_type rtg`	(outer informedness)
- Predictor / decoder in the script:
  - `--predictor_type standard_conv`
  - `--decoder_field None`

To change the graph or informedness type for this experiment, edit these flags inside `run_traffic_prediction.sh`.

To run other combinations (e.g. different inner/outer informedness or spatial resolutions), add more lines to `run_variations` or modify the existing one.

---

## `--graph_data`: where to plug in adjacency

All three scripts forward a `--graph_data` argument to `Run_cde.py`. This should be a NumPy `.npz` file that at least contains an adjacency matrix and, optionally, node identifiers. The exact keys expected are determined by the underlying GCDE implementation, but for the provided datasets the files look like:

- **Traffic (PEMS08)** – `datasets/PEMS08/PEMS08_adj.npz`  
  Contains:
  - `rtg.npy` – adjacency matrix used when `outer_g_type = "rtg"`
  - `nodes.npy` – node IDs as strings

- **River discharge (runoff_weser)** – `datasets/runoff_weser/runoff_weser_adj.npz`  
  Contains:
  - `rtg.npy` – adjacency matrix used when `outer_g_type = "rtg"`

- **Advection simulation** – `datasets/spatial_res_exp/.../adjacency_original.npz`  
  Contains:
  - `A.npy` – adjacency matrix on the coarse grid
  - `node_ids.npy` – node IDs

To use your own graph:

1. Create a `.npz` file with your adjacency matrix (and optional node IDs).
2. Point `--graph_data` in the relevant bash script to your file.
3. Choose `outer_g_type` (and, if needed, `g_type`) to match how the underlying model expects to interpret that adjacency.

---

## Inner vs. outer informedness: `g_type` and `outer_g_type`

From the perspective of these scripts:

- **`g_type` (inner informedness)**  
  Controls how the *inner* dynamics of the model use graph information.

- **`outer_g_type` (outer informedness)**  
  Controls how the *outer* graph operator / adjacency is constructed and applied.

Available values for both `g_type` and `outer_g_type` in this implementation are:

- `rtg` – "real topology graph" (graph informed): uses the given adjacency structure from `--graph_data` (or the default graph) as the primary source of spatial information.
- `agc` – adaptive graph convolution: learns an adjacency (or re-weights the given one) via an adaptive graph convolution module, adding a learnable, data-driven notion of neighbourhood.
- `id` – identity: uses an identity graph (no spatial aggregation), so each node evolves independently in space and only interacts through the temporal dynamics.

How these values are used in the provided scripts:

- Traffic (`run_traffic_prediction.sh`): `g_type = agc`, `outer_g_type = rtg`.
- River discharge (`run_river_discharge_prediction.sh`): `g_type = agc`, `outer_g_type = rtg`.
- Advection (`run_advection_simulation_prediction.sh`): sets `g_type = agc` and `outer_g_type = rtg` via the `run_variations` list; the configs also contain `g_type = rtg`, `outer_g_type = rtg` as defaults.

In practice:

- To change **inner informedness**, edit `--g_type` in the bash script (and/or `g_type` in the corresponding config under `[model]`).
- To change **outer informedness**, edit `--outer_g_type` in the bash script (and/or `outer_g_type` in the config).

### Allowed values and CLI flags

The `Run_cde.py --help` output exposes these flags:

- `--g_type G_TYPE`
- `--outer_g_type OUTER_G_TYPE`

It does not list choices explicitly; the supported strings are defined by the GCDE / INDEQS implementation. For this codebase, the supported values are:

- `rtg` – real topology graph (graph informed)
- `agc` – adaptive graph convolution
- `id` – identity (no spatial aggregation)

The examples and configs in this repository currently use `rtg` and `agc`; `id` is available if you want to run purely temporal (spatially independent) baselines.

