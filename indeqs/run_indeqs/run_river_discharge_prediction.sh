cd ../model && \
uv run python3 Run_cde.py \
--configfile ../run_indeqs/configs/runoff_weser.conf \
--dataset ../run_indeqs/datasets/runoff_weser/ts_weser_runoff_daily.npz \
--datasetname water_discharge_prediction \
--graph_data ../run_indeqs/datasets/runoff_weser/runoff_weser_adj.npz \
--log_dir ../run_indeqs/output \
--outer_g_type rtg \
--g_type agc \
--adj_power 1 \
--predictor_type standard_conv \
--decoder_field None