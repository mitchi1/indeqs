readarray -t run_variations <<'EOF'
rtg agc 64 1 standard_conv None
EOF

for index in "${!run_variations[@]}";
do
	read -r outer inner num_nodes spatial_res_k predictor field <<< "${run_variations[index]}"

	# choose relevant node indices based on num_nodes
	if [[ "$num_nodes" -eq 4 ]]; then
		node_indices="0,1"
	elif [[ "$num_nodes" -eq 8 ]]; then
		node_indices="0,1,2,5"
	elif [[ "$num_nodes" -eq 16 ]]; then
		node_indices="0,1,2,5,6,8,12"
	elif [[ "$num_nodes" -eq 32 ]]; then
		node_indices="0,1,2,5,6,7,8,10,12,14,16,18,19,20,25"
	elif [[ "$num_nodes" -eq 64 ]]; then
		node_indices="0,1,2,3,5,6,7,8,10,11,12,13,14,16,18,19,20,22,25,27,31,34,36,37,43,45,47,53"
	elif [[ "$num_nodes" -eq 128 ]]; then
                node_indices="0,1,2,3,5,6,7,8,10,11,12,13,14,16,18,19,20,22,24,25,27,28,29,30,31,34,35,36,37,38,39,40,42,43,45,47,48,51,53,56,60,62,64,70,73,74,75,76,82,83,87,88,90,94,96,101,116,119"
	else
		node_indices=""
	fi

cd ../model && \
uv run python3 Run_cde.py \
--configfile ../run_indeqs/configs/advection_simulation.conf \
--dataset ../run_indeqs/datasets/spatial_res_exp/n${num_nodes}_k${spatial_res_k}_T24_sim_data/n${num_nodes}_k${spatial_res_k}_T24_sim_data.npz \
--datasetname advection_simulation_prediction \
--graph_data ../run_indeqs/datasets/spatial_res_exp/n${num_nodes}_k${spatial_res_k}_T24_sim_data/adjacency_original.npz \
--log_dir ../run_indeqs/output \
--outer_g_type $outer \
--g_type $inner \
--adj_power 1 \
--spatial_resolution_test True \
--train_on_given_indices True \
--original_node_num $num_nodes \
--num_nodes $(((${num_nodes}-1)*${spatial_res_k}+1)) \
--node_indices "$node_indices" \
--predictor_type $predictor \
--decoder_field $field
done
