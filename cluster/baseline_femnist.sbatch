#!/usr/bin/env bash
#SBATCH --job-name=baseline_femnist
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=%x_%j.out
set -euo pipefail
cd "${SNOWFL_REPO:-$PWD}"
if [[ -n "${SNOWFL_CONTAINER:-}" ]]; then
  _APPT="${SNOWFL_APPT:-apptainer}"
  _SIF="${SNOWFL_SIF:-$PWD/snowfl.sif}"
  PYRUN=("${_APPT}" exec --nv --bind "${SNOWFL_BIND:-$PWD}" "${_SIF}" python3.8)
else
  source ./venv/bin/activate
  PYRUN=(python3)
fi

M="${SNOWFL_METHOD:?missing SNOWFL_METHOD}"
NR="${SNOWFL_NUM_ROUNDS:-200}"
SEED="${SNOWFL_SEED:-15}"
SAVE="${SNOWFL_SAVE_PATH:-results_snowfl/femnist/BASE_${M}_S${SEED}_T${NR}.pkl}"

EXTRA_YAML=""
case "$M" in
  scalefl)     ARGS="server.strategy.class=src.server.strategies.ScaleFLFedAvg app.client.class=src.apps.clients.ReeFLClassificationClient app.class=src.apps.ScaleFLClassificationApp models.net.args.ee_layer_locations=[11,26,46,-1] app.args.width_scaling=[0.7,0.7,0.75,1.0] app.args.send_full_local_state=False app.args.training_loss=inclusive app.args.pruning_mode=['scale','scale','scale','scale'] app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular";;
  heterofl)    ARGS="server.strategy.class=src.server.strategies.HeteroFLFedAvg app.client.class=src.apps.clients.ScaleFLClassificationClient app.class=src.apps.ScaleFLClassificationApp models.net.args.ee_layer_locations=[-1,-1,-1,-1] models.net.args.allow_dup_exits=True app.args.width_scaling=[0.36,0.5,0.72,1.0] app.args.send_full_local_state=False app.args.training_loss=exclusive app.args.static_bn=True app.args.pruning_mode=['scale','scale','scale','scale']";;
  depthfl)     ARGS="server.strategy.class=src.server.strategies.EarlyExitFedAvgSC app.client.class=src.apps.clients.ReeFLClassificationClient app.class=src.apps.ScaleFLClassificationApp models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['depth','depth','depth','depth'] app.args.training_loss=inclusive app.client.args.kl_loss=all app.client.args.kl_softmax_temp=1.0 app.client.args.kl_consistency_weight=1.0 app.client.args.kl_ramp_rounds=${SNOWFL_KRAMP:-300} app.args.static_bn=False";;
  inclusivefl) ARGS="server.strategy.class=src.server.strategies.InclusiveFL app.class=src.apps.InclusiveFLClassificationApp app.client.class=src.apps.clients.ReeFLClassificationClient models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=inclusivefl";;
  reefl)       EXTRA_YAML="configs/reeFL/accumulator/reefl_resnet_net.yaml"; ARGS="server.strategy.class=src.server.strategies.EarlyExitFedAvg app.client.class=src.apps.clients.ReeFLClassificationClient app.class=src.apps.ReeFLClassificationApp models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=inclusive app.client.args.kl_loss=dynamic_ma app.client.args.kl_consistency_weight=1.0 app.client.args.kl_softmax_temp=1.0 app.client.args.kl_ramp_rounds=${SNOWFL_KRAMP:-300}";;
  darkdistill) ARGS="models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['none','none','none','none'] app.args.training_loss=depthfl server.strategy.class=src.server.strategies.darkdistill_fedavg.DarkDistillFedAvg app.class=src.apps.darkdistill_classification_app.DarkDistillClassificationApp app.client.class=src.apps.clients.darkdistill_classification_client.DarkDistillClassificationClient";;
  fjord)       ARGS="server.strategy.class=src.server.strategies.FjORDFedAvg app.client.class=src.apps.clients.fjord_classification_client.FjORDClassificationClient app.class=src.apps.ScaleFLClassificationApp models.net.args.ee_layer_locations=[-1,-1,-1,-1] models.net.args.allow_dup_exits=True app.args.width_scaling=[0.36,0.5,0.72,1.0] app.args.send_full_local_state=True app.args.know_distill=True app.args.training_loss=exclusive app.args.static_bn=True app.args.pruning_mode=['scale','scale','scale','scale'] server.strategy.args.fjord_structural=False server.strategy.args.know_distill=True";;
  *) echo "[FAIL] unknown SNOWFL_METHOD=$M"; exit 1 ;;
esac

RUNDIR="${SNOWFL_RUN_DIR:-${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/femnist_BASE_${M}_S${SEED}_T${NR}}"; mkdir -p "$RUNDIR/models"; export SNOWFL_RUN_DIR="$RUNDIR"
if [ -f "$RUNDIR/models/last_round_saved.pkl" ]; then echo "[RESUME] $M from $RUNDIR"; else rm -f "$SAVE" "$SAVE.lock"; echo "[FRESH] $M"; fi
echo "[$(date '+%F %T')] FEMNIST-BASELINE method=$M T=$NR save=$SAVE (RESUMABLE @ $RUNDIR)"
[ -n "${SNOWFL_FULL_RESUME:-}" ] && export APPTAINERENV_SNOWFL_FULL_RESUME="$SNOWFL_FULL_RESUME"
[ -n "${SNOWFL_SERVER_EVAL_PERM:-}" ] && export APPTAINERENV_SNOWFL_SERVER_EVAL_PERM="$SNOWFL_SERVER_EVAL_PERM"
"${PYRUN[@]}" main.py femnist_resnet.yaml ${EXTRA_YAML} \
  app.run.num_rounds=${NR} app.run.test_every_n=${SNOWFL_TEST_EVERY:-10} app.run.lr_decay_total_steps=${NR} app.run.save_every_n=10 \
  server.strategy.args.min_fit_clients=38 simulation.num_clients=381 \
  simulation.max_concurrent_clients="${SNOWFL_MAXCONC:-8}" \
  data.args.reset=False vram="${SNOWFL_VRAM:-2000}" wandb_args.mode=disabled seed=${SEED} \
  models.net.args.no_of_exits=4 \
  $ARGS \
  app.args.save_log_file="${SAVE}"
echo "[$(date '+%F %T')] FEMNIST-BASELINE $M done -> $SAVE"
