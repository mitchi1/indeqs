cd ../model && \
uv run python3 Run_cde.py \
--configfile ../run_indeqs/configs/traffic_pems08.conf \
--dataset ../run_indeqs/datasets/PEMS08/PEMS08_data.npz \
--datasetname traffic_prediction \
--graph_data ../run_indeqs/datasets/PEMS08/PEMS08_adj.npz \
--log_dir ../run_indeqs/output \
--outer_g_type rtg \
--g_type agc \
--adj_power 1 \
--predictor_type standard_conv \
--decoder_field None