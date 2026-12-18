#!/bin/sh
# Warm the always-resident embedding model after llama-swap starts.
# llama-swap only loads a model on a request; ttl: 0 then keeps it loaded.
for _ in $(seq 1 60); do
    if curl -fsS --max-time 120 -H 'Content-Type: application/json' \
        -d '{"model":"embedding-model","input":"warm"}' \
        http://127.0.0.1:10001/v1/embeddings >/dev/null 2>&1; then
        exit 0
    fi
    sleep 2
done
exit 1
