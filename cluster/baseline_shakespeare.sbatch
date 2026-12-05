#!/usr/bin/env bash

#SBATCH --job-name=baseline_shakespeare
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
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
NL="${SNOWFL_NLAYERS:-4}"
LN="${SNOWFL_GRU_LN:-False}"
_TAG="${SNOWFL_TAG:-BASE}"
SAVE="${SNOWFL_SAVE_PATH:-results_snowfl/shakespeare/${_TAG}_${M}_S${SEED}_T${NR}.pkl}"
RUNDIR="${SNOWFL_RUN_DIR:-${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/shake_${_TAG}_${M}_S${SEED}_T${NR}}"; mkdir -p "$RUNDIR/models"; export SNOWFL_RUN_DIR="$RUNDIR"
if [ -f "$RUNDIR/models/last_round_saved.pkl" ]; then echo "[RESUME] $M from $RUNDIR"; else rm -f "$SAVE" "$SAVE.lock"; echo "[FRESH] $M"; fi

STRAT=src.server.strategies.EarlyExitFedAvgSC
CLIENT=src.apps.clients.ReeFLClassificationClient
APPCLS=src.apps.ScaleFLClassificationApp
TLOSS=depthfl
KL=''
KLW=1.0
KLT=1.0
KRAMP=0
EXITW=uniform
PRUNE="['none','none','none','none']"
WIDTH="[1.0,1.0,1.0,1.0]"
EE="[1,2,3,-1]"
EXTRA=()
EXTRACFG=""

case "${M}" in
  darkdistill) KL=''; TLOSS=depthfl; STRAT=src.server.strategies.darkdistill_fedavg.DarkDistillFedAvg; CLIENT=src.apps.clients.darkdistill_classification_client.DarkDistillClassificationClient; APPCLS=src.apps.darkdistill_classification_app.DarkDistillClassificationApp
               PRUNE="['none','none','none','none']"; WIDTH="[1.0,1.0,1.0,1.0]"; EE="[1,2,3,4]"; EXTRA=("server.strategy.args.darkdistill.backbone=gru") ;;
  fjord)       KL=''; TLOSS=exclusive; STRAT=src.server.strategies.FjORDFedAvg; CLIENT=src.apps.clients.ReeFLClassificationClient
               SF=False; PRUNE="['scale','scale','scale','scale']"; WIDTH="[0.354,0.5,0.707,1.0]"; EE="[-1,-1,-1,-1]"; EXTRA=("models.net.args.allow_dup_exits=True" "server.strategy.args.fjord_structural=True") ;;
  depthfl)     KL=all;         KLW=1.0; KRAMP="${SNOWFL_KRAMP:-300}"; TLOSS=inclusive ;;
  reefl)       KL=dynamic_ma;  KLW=1.0; KLT=1.0; KRAMP="${SNOWFL_KRAMP:-300}"; TLOSS=inclusive
               STRAT=src.server.strategies.EarlyExitFedAvg
               CLIENT=src.apps.clients.ReeFLClassificationClient
               APPCLS=src.apps.ReeFLClassificationApp
               PRUNE="['none','none','none','none']"; WIDTH="[1.0,1.0,1.0,1.0]"; EE="[1,2,3,-1]"
               EXTRACFG="configs/reeFL/dataset/shake_gru.yaml" ;;
  reefl_shared) KL=''; KLW=1.0; KRAMP=0; TLOSS=inclusive
               STRAT=src.server.strategies.EarlyExitFedAvg
               CLIENT=src.apps.clients.ReeFLClassificationClient
               APPCLS=src.apps.ReeFLClassificationApp
               PRUNE="['none','none','none','none']"; WIDTH="[1.0,1.0,1.0,1.0]"; EE="[1,2,3,-1]"
               EXTRACFG="configs/reeFL/dataset/shake_gru.yaml" ;;
  inclusivefl) KL='';          TLOSS=inclusivefl; STRAT=src.server.strategies.InclusiveFL; APPCLS=src.apps.InclusiveFLClassificationApp ;;
  scalefl)     KL=forward;     KLW=0.05; KLT=3.0; KRAMP=${NR}; EXITW=triangular; TLOSS=inclusive; STRAT=src.server.strategies.ScaleFLFedAvg; CLIENT=src.apps.clients.ReeFLClassificationClient
               PRUNE="['scale','scale','scale','scale']"; WIDTH="[0.7,0.7,0.75,1.0]" ;;
  heterofl)    KL=''; TLOSS=exclusive; STRAT=src.server.strategies.ScaleFLFedAvg; CLIENT=src.apps.clients.ReeFLClassificationClient
               SF=False; PRUNE="['scale','scale','scale','scale']"; WIDTH="[0.354,0.5,0.707,1.0]"; EE="[-1,-1,-1,-1]"; EXTRA=("models.net.args.allow_dup_exits=True") ;;
  *) echo "[FAIL] unknown SNOWFL_METHOD=${M}"; exit 1 ;;
esac

if [ "${NL}" != "4" ]; then
  case "${M}" in
    darkdistill|depthfl|reefl|reefl_shared|inclusivefl)
        EE="[0,1,3,-1]";     WIDTH="[1.0,1.0,1.0,1.0]" ;;
    heterofl|fjord)
        EE="[-1,-1,-1,-1]";  WIDTH="[0.31,0.47,0.69,1.0]" ;;
    scalefl)
        EE="[2,4,6,-1]";     WIDTH="[0.635,0.675,0.805,1.0]" ;;
  esac
fi
echo "[LADDER] NL=${NL} M=${M} EE=${EE} WIDTH=${WIDTH} PRUNE=${PRUNE} HEAD_LN=${LN}"

echo "[$(date '+%F %T')] SHAKE-BASELINE method=${M} strat=${STRAT} client=${CLIENT} app=${APPCLS} tloss=${TLOSS} kl=${KL} klw=${KLW} prune=${PRUNE} width=${WIDTH} ee=${EE} T=${NR} save=${SAVE}"

[ -n "${SNOWFL_FULL_RESUME:-}" ] && export APPTAINERENV_SNOWFL_FULL_RESUME="$SNOWFL_FULL_RESUME"
"${PYRUN[@]}" main.py shakespeare_snowfl.yaml ${EXTRACFG} \
  app.run.num_rounds=${NR} app.run.test_every_n=${SNOWFL_TEST_EVERY:-10} \
  app.run.lr_decay_total_steps=${NR} app.run.save_every_n=10 \
  server.strategy.args.min_fit_clients=10 \
  simulation.num_clients=100 simulation.max_concurrent_clients=2 \
  data.args.reset=False vram=2000 wandb_args.mode=disabled seed=${SEED} \
  server.strategy.class=${STRAT} \
  app.client.class=${CLIENT} \
  app.class=${APPCLS} \
  app.args.training_loss=${TLOSS} \
  app.client.args.kl_loss="${KL}" \
  app.client.args.kl_consistency_weight=${KLW} \
  app.client.args.kl_softmax_temp=${KLT} \
  app.client.args.kl_ramp_rounds=${KRAMP} \
  app.client.args.exit_weighting=${EXITW} \
  "app.args.pruning_mode=${PRUNE}" \
  "app.args.width_scaling=${WIDTH}" \
  models.net.args.no_of_exits=4 \
  models.net.args.num_layers=${NL} \
  models.net.args.head_ln=${LN} \
  "models.net.args.ee_layer_locations=${EE}" \
  app.args.send_full_local_state=${SF:-True} \
  "${EXTRA[@]}" \
  ${SNOWFL_XARGS:-} \
  app.args.save_log_file="${SAVE}"

echo "[$(date '+%F %T')] SHAKE-BASELINE ${M} done -> ${SAVE}"
