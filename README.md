#### Accessing Rahti using oc
- `oc login https://api.2.rahti.csc.fi:6443 --web`

#### Accessing Puhti via ssh
model-lake-data
- `ssh -v abashir@puhti.csc.fi`

- keys for allas: `cat ~/.config/rclone/rclone.conf`. Copy the keys.

#### Setting up mlflow on csc
- oc apply -f ./k8s/mlflow-deployment-csc.yaml -n llm-train
- oc expose service mlflow-service -n llm-train --port=5000
- oc annotate route mlflow-service --overwrite haproxy.router.openshift.io/timeout=60s -n llm-train
- oc patch route mlflow-service -n llm-train -p '{"spec":{"tls":{"insecureEdgeTerminationPolicy":"Redirect","termination":"edge"}}}'

For better security and not exposing the mlflow to the internet:
- oc delete route mlflow-service -n llm-train
- oc port-forward svc/mlflow-service 5000:5000 -n llm-train

#### Setting up ollama on csc
- oc apply -f ./k8s/ollama-deployment-csc.yaml
- Download the model first: oc exec deployment/ollama -n llm-train -- ollama pull llama3
- To delete a model: oc exec -it deployment/ollama -n llm-train -- ollama rm llama3
- oc port-forward svc/ollama-service 11434:11434 -n llm-train
- directly chat with the model: oc exec -it deployment/ollama -n llm-train -- ollama run llama3

#### Setting up telemetry on csc
- oc port-forward svc/grafana-service 3000:3000 -n llm-train
- oc port-forward svc/prometheus-service 9090:9090 -n llm-train
- grafana login and password: admin / prom-operator

#### Misc
- to change os project: oc project llm-train
- to access the llm machine: clear

- to run vllm locally, use following:

vllm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --dtype half \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.70 \
    --enforce-eager \
    --no-enable-prefix-caching \
    --max-num-seqs 1 \
    --max-num-batched-tokens 2048 \
    --attention-backend FLASH_ATTN

- interact with roihu: 'ssh roihu-gpu'

To access the llm, on the cloud, create a portforwarding connection:

ssh -N \
  -L 11435:127.0.0.1:11434 \
  ubuntu@128.214.254.46

Now the llm can be accessed on localhost:11435

- Manually running the queued job: python -m distillation.worker JOB_ID
- Run the evaluation: python -m evaluation.worker
- mount model directory to minikube: minikube mount /home/atif/Desktop/summer-internship/model-lake-modular/distilled_models:/model-lake/models