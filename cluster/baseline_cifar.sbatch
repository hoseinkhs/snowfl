#!/usr/bin/env bash
#SBATCH --job-name=baseline_cifar
#SBATCH --time=02:55:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
set -uo pipefail
cd "${SNOWFL_REPO:-$PWD}"
if [[ -n "${SNOWFL_CONTAINER:-}" ]]; then
  _APPT="${SNOWFL_APPT:-apptainer}"
  _SIF="${SNOWFL_SIF:-$PWD/snowfl.sif}"
  PYRUN=("${_APPT}" exec --nv --bind "${SNOWFL_BIND:-$PWD}" "${_SIF}" python3.8)
else
  source ./venv/bin/activate; PYRUN=(python3)
fi
M="${SNOWFL_METHOD:?missing SNOWFL_METHOD}"
CELL="${SNOWFL_CELL:?missing SNOWFL_CELL}"
NR="${SNOWFL_NUM_ROUNDS:-200}"; SEED="${SNOWFL_SEED:-15}"; MAXCONC="${SNOWFL_MAXCONC:-8}"
NPERM=256; REGROUP=10; MINSTAY=10; WARMUP=2; EMA="${SNOWFL_EMA:-0.85}"; FREEZE="${SNOWFL_FREEZE:-$((NR*3/4))}"
case "$CELL" in
  c10a01)  CFG=cifar10.yaml;  A=0.1; DIR=cifar10_a0.1;  NC=10  ;;
  c10a05)  CFG=cifar10.yaml;  A=0.5; DIR=cifar10_a0.5;  NC=10  ;;
  c100a01) CFG=cifar100.yaml; A=0.1; DIR=cifar100_a0.1; NC=100 ;;
  c100a05) CFG=cifar100.yaml; A=0.5; DIR=cifar100_a0.5; NC=100 ;;
  *) echo "[FAIL] unknown SNOWFL_CELL=$CELL"; exit 1 ;;
esac
EXTRA_YAML=""
case "$M" in
  scalefl)     ARGS="models.net.args.ee_layer_locations=${SNOWFL_EE:-[23,32,43,-1]} app.args.width_scaling=${SNOWFL_WIDTH:-[0.5,0.625,0.797,1.0]} app.args.send_full_local_state=False app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=inclusive server.strategy.class=src.server.strategies.ScaleFLFedAvg app.client.class=src.apps.clients.ReeFLClassificationClient app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=${SNOWFL_KLT:-3.0} app.client.args.kl_consistency_weight=${SNOWFL_KLW:-0.05} app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular";;
  sniptest)    ARGS="models.net.args.ee_layer_locations=[11,26,46,-1] app.args.width_scaling=[0.7,0.7,0.75,1.0] app.args.send_full_local_state=False app.args.pruning_mode=['snip','snip','snip','none'] app.args.training_loss=inclusive server.strategy.class=src.server.strategies.ScaleFLFedAvg app.client.class=src.apps.clients.ReeFLClassificationClient app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular";;
  heterofl)    ARGS="models.net.args.ee_layer_locations=[-1,-1,-1,-1] models.net.args.allow_dup_exits=True app.args.width_scaling=[0.36,0.5,0.72,1.0] app.args.send_full_local_state=False app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=exclusive app.args.static_bn=True server.strategy.class=src.server.strategies.HeteroFLFedAvg app.client.class=src.apps.clients.ScaleFLClassificationClient";;
  depthfl)     ARGS="models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['depth','depth','depth','depth'] server.strategy.class=src.server.strategies.EarlyExitFedAvgSC app.client.class=src.apps.clients.ReeFLClassificationClient app.args.training_loss=inclusive app.client.args.kl_loss=all app.client.args.kl_softmax_temp=1.0 app.client.args.kl_consistency_weight=1.0 app.client.args.kl_ramp_rounds=300 app.args.static_bn=False";;
  inclusivefl) ARGS="models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] server.strategy.class=src.server.strategies.InclusiveFL app.class=src.apps.InclusiveFLClassificationApp app.args.pruning_mode=['scale','scale','scale','scale'] app.client.class=src.apps.clients.ReeFLClassificationClient app.args.training_loss=inclusivefl";;
  reefl)       EXTRA_YAML="configs/reeFL/accumulator/reefl_resnet_net.yaml"; ARGS="models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.client.class=src.apps.clients.ReeFLClassificationClient server.strategy.class=src.server.strategies.EarlyExitFedAvg app.class=src.apps.ReeFLClassificationApp app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=inclusive app.client.args.kl_loss=dynamic_ma app.client.args.kl_consistency_weight=1.0 app.client.args.kl_softmax_temp=1.0 app.client.args.kl_ramp_rounds=300 models.net.optimizer.args.momentum=0.0 models.net.optimizer.args.weight_decay=0.0 models.net.optimizer.args.nesterov=False";;
  darkdistill) ARGS="models.net.args.ee_layer_locations=[4,11,25,-1] app.args.width_scaling=[1.0,1.0,1.0,1.0] app.args.pruning_mode=['none','none','none','none'] app.args.training_loss=depthfl server.strategy.class=src.server.strategies.darkdistill_fedavg.DarkDistillFedAvg app.class=src.apps.darkdistill_classification_app.DarkDistillClassificationApp app.client.class=src.apps.clients.darkdistill_classification_client.DarkDistillClassificationClient ${SNOWFL_DD_XARGS:-}";;
  fjord)       ARGS="models.net.args.ee_layer_locations=[-1,-1,-1,-1] models.net.args.allow_dup_exits=True app.args.width_scaling=[0.36,0.5,0.72,1.0] app.args.pruning_mode=['scale','scale','scale','scale'] app.args.training_loss=exclusive app.args.static_bn=True app.args.send_full_local_state=False server.strategy.class=src.server.strategies.HeteroFLFedAvg app.client.class=src.apps.clients.fjord_od_classification_client.FjORDODClient app.class=src.apps.ScaleFLClassificationApp";;
  snowfl|snowfllite) [ "$M" = snowfllite ] && { NPERM=8; REGROUP=1; MINSTAY=1; WARMUP=0; }
               ARGS="models.net.args.ee_layer_locations=[11,26,46,-1] app.args.width_scaling=[0.7,0.7,0.75,1.0] app.args.pruning_mode=['snip','snip','snip','none'] app.args.training_loss=inclusive app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular app.args.send_full_local_state=False app.args.static_bn=True server.strategy.class=src.server.strategies.SNOWFLFedAvg app.client.class=src.apps.clients.SNOWFLClassificationClient app.class=src.apps.SNOWFLClassificationApp server.strategy.args.bn_bootstrap=False server.strategy.args.bn_sync_every=0 server.strategy.args.bn_on_regroup=False server.strategy.args.bn_calib_source=val server.strategy.args.bn_calib_batches=64 server.strategy.args.runtime_owen_schedule=True server.strategy.args.owen_agg_warmup=30 server.strategy.args.owen_clip_floor=0.1 server.strategy.args.owen_clip_ceil=10 server.strategy.args.per_exit_floor_scale=${OWENFLOOR:-0.1} server.strategy.valuation.class=src.server.strategies.valuations.OwenMC server.strategy.valuation.args.model_name=net server.strategy.valuation.args.num_classes=${NC} server.strategy.valuation.args.similarity=cosine server.strategy.valuation.args.aggressive_mode=False server.strategy.valuation.args.use_target_in_shapley=False server.strategy.valuation.args.gamma_schedule=const server.strategy.valuation.args.gamma=0.99 server.strategy.valuation.args.temp0=0.5 server.strategy.valuation.args.temp1=0.5 server.strategy.valuation.args.beta0=1.8 server.strategy.valuation.args.beta1=2.2 server.strategy.valuation.args.alpha=0.05 server.strategy.valuation.args.lam=0.02 server.strategy.valuation.args.lam_schedule=off server.strategy.valuation.args.clip_min=0.00 server.strategy.valuation.args.intra_mix_eps=0.00 server.strategy.valuation.args.normalize_round=False server.strategy.valuation.args.additive_utility=False server.strategy.valuation.args.stale_half_life=6 server.strategy.valuation.args.strict_equal_groups=True server.strategy.valuation.args.map_best_to_deepest=True server.strategy.valuation.args.neutral_value=1.0 server.strategy.valuation.args.ema_decay=${EMA} server.strategy.valuation.args.idle_ema=0.0 server.strategy.valuation.args.regroup_every=${REGROUP} server.strategy.valuation.args.min_stay_rounds=${MINSTAY} server.strategy.valuation.args.warmup_rounds=${WARMUP} server.strategy.valuation.args.n_perm=${NPERM} server.strategy.valuation.args.regroup_freeze_after=${FREEZE}";;
  *) echo "[FAIL] unknown SNOWFL_METHOD=$M"; exit 1 ;;
esac
PKL="results_snowfl/${DIR}/${SNOWFL_PREFIX:-NODE}_${M}_S${SEED}_T${NR}.pkl"
RUNDIR="${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/${SNOWFL_PREFIX:-NODE}_cifar_${M}_${CELL}_S${SEED}"; mkdir -p "$RUNDIR/models"; export SNOWFL_RUN_DIR="$RUNDIR"
if [ -f "$RUNDIR/models/last_round_saved.pkl" ]; then echo "[RESUME] $M $CELL from $RUNDIR"; else rm -f "$PKL" "$PKL.lock"; echo "[FRESH] $M $CELL"; fi
BASE="app.run.test_every_n=${SNOWFL_TEST_EVERY:-10} app.run.num_rounds=${NR} app.run.lr_decay_total_steps=${NR} app.run.save_every_n=10 vram=2000 server.strategy.args.min_fit_clients=10 simulation.num_clients=100 simulation.max_concurrent_clients=${MAXCONC} wandb_args.mode=disabled models.net.args.no_of_exits=4 seed=${SEED} data.args.reset=False"
echo "[$(date '+%F %T')] CIFAR-BASE $M $CELL -> $PKL (RESUMABLE @ $RUNDIR)"
[ -n "${SNOWFL_FULL_RESUME:-}" ] && export APPTAINERENV_SNOWFL_FULL_RESUME="$SNOWFL_FULL_RESUME"
"${PYRUN[@]}" main.py $CFG $EXTRA_YAML $BASE "data.args.lda_alpha={${A}:100}" $ARGS ${SNOWFL_XARGS:-} app.args.save_log_file="$PKL"
echo "[$(date '+%F %T')] CIFAR-BASE $M $CELL done -> $PKL"
