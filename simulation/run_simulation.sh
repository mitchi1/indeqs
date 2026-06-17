uv run python3 -m scripts.create_sim_data \
        --init-before-subdivide \
        --init-method heat \
        --num-nodes 4 \
        --spatial-res-factor 1 \
        --spatial-interval-length 1 \
        --edge-length 64 \
        --virtual-before-abs 64 \
        --virtual-before-count 3 \
        --virtual-match \
        --num-series 1 \
        --num-workers 1 \
        --threads-per-worker 1 \
        --graph-seed 1337 \
        --ts-seed 0 \
        --layout spring_weights \
        --spring-k 1 \
        --graph-type gnr \
        --gnr-p 0.3 \
        --time-steps 24 \
        --time-delta 8.0 \
        --sampling-steps 1_024 \
        --measurement-sampling 1_024 \
        --save-animation \
        --fps 5 \
        --hide-virtual-edges \
        --azim -65 \
        --output-base-dir ./output
        #--save-node-ts-animation \
        #--save-sim \
        #--hide-virtual-before-nodes \
        #--hide-virtual-after-nodes \
        #--save-edges-npz 
        #--node-ts-include-virtual \
