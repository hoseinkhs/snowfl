#!/usr/bin/env bash

#SBATCH --job-name=snowfl_leaf
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=65536M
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


DATASET="${SNOWFL_DATASET:?missing SNOWFL_DATASET (femnist|shakespeare)}"
NR="${SNOWFL_NUM_ROUNDS:-200}"
SEED="${SNOWFL_SEED:-15}"
VARIANT="${SNOWFL_VARIANT:-lite}"

if [ "${SNOWFL_FEMW:-0}" = 1 ]; then
  : "${SNOWFL_EE:=[-1,-1,-1,-1]}"; : "${SNOWFL_WIDTH:=[0.36,0.5,0.72,1.0]}"; : "${SNOWFL_TLOSS:=exclusive}"
  : "${SNOWFL_XARGS:=models.net.args.allow_dup_exits=True app.client.args.kl_loss=}"
fi
if [ "${SNOWFL_SHKDK:-0}" = 1 ]; then
  : "${SNOWFL_EE:=[0,1,3,-1]}"; : "${SNOWFL_WIDTH:=[1.0,1.0,1.0,1.0]}"; : "${SNOWFL_NLAYERS:=8}"; : "${SNOWFL_GRU_LN:=True}"; : "${SNOWFL_PERTIER_LN:=all}"
  : "${SNOWFL_XARGS:=data.args.dataset_fl_root=./datasets/ReeFL/FL/shakespeare_speaker_v2 app.client.args.kl_loss=all app.client.args.kl_softmax_temp=1.0 app.client.args.kl_consistency_weight=1.0 app.client.args.kl_ramp_rounds=300 app.client.args.exit_weighting=uniform}"
fi
case "${DATASET}" in
  femnist)
    YAML=femnist_resnet.yaml; EE="${SNOWFL_EE:-[11,26,46,-1]}"; NC=62; PRUNE="['snip','snip','snip','none']"
    WDEF="[0.7,0.7,0.75,1.0]"; NETEXTRA=()
    NUMCLIENTS=381; MINFIT=38; MAXCONC="${SNOWFL_MAXCONC:-2}" ;;
  shakespeare)
    YAML=shakespeare_snowfl.yaml; NC=80; PRUNE="['scale','scale','scale','none']"
    NL="${SNOWFL_NLAYERS:-4}"
    if [ "${NL}" = "4" ]; then _EEDEF="[1,2,3,-1]";  WDEF="[0.7,0.7,0.75,1.0]"
    else                       _EEDEF="[2,4,6,-1]";  WDEF="[0.635,0.675,0.805,1.0]"; fi
    EE="${SNOWFL_EE:-$_EEDEF}"
    NETEXTRA=("models.net.args.num_layers=${NL}" "models.net.args.head_ln=${SNOWFL_GRU_LN:-False}")
    NUMCLIENTS=100; MINFIT=10; MAXCONC="${SNOWFL_MAXCONC:-2}" ;;
  *) echo "[FAIL] unknown SNOWFL_DATASET=${DATASET}"; exit 1;;
esac
_LTAG="${SNOWFL_TAG:-LEAF}"
if [ "${DATASET}" = "shakespeare" ]; then
  SAVE="${SNOWFL_SAVE_PATH:-results_snowfl/shakespeare/${_LTAG}_SHAKESPEARE_${VARIANT}_NL${NL:-4}_g${SNOWFL_GAMMA:-0.99}_S${SEED}_T${NR}.pkl}"
else
  SAVE="${SNOWFL_SAVE_PATH:-results_snowfl/${DATASET}/LEAF_${DATASET^^}_${VARIANT}_T${NR}.pkl}"
fi
if [ "${DATASET}" = "shakespeare" ]; then
  _RDDEF="${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/leaf_${_LTAG}_shakespeare_${VARIANT}_NL${NL:-4}_g${SNOWFL_GAMMA:-0.99}_S${SEED}_T${NR}"
else
  _RDDEF="${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/leaf_${DATASET}_${VARIANT}_S${SEED}_T${NR}"
fi
RUNDIR="${SNOWFL_RUN_DIR:-${_RDDEF}}"
mkdir -p "$RUNDIR/models"; export SNOWFL_RUN_DIR="$RUNDIR"; export APPTAINERENV_SNOWFL_RUN_DIR="$RUNDIR"
if [ -f "$RUNDIR/models/last_round_saved.pkl" ]; then echo "[RESUME] leaf from $RUNDIR"; else echo "[FRESH] leaf $RUNDIR"; fi
echo "[LADDER] dataset=${DATASET} NL=${NL:-n/a} EE=${EE} WIDTH=${SNOWFL_WIDTH:-${WDEF}} PRUNE=${SNOWFL_PRUNE:-${PRUNE}} HEAD_LN=${SNOWFL_GRU_HEAD_LN:-${SNOWFL_GRU_LN:-False}} PERTIER_LN=${SNOWFL_PERTIER_LN:-off}"

case "${VARIANT}" in
  lite)  REGROUP=10; MINSTAY=10; WARMUP=2; NPERM=32 ;;
  macro|full) REGROUP=10; MINSTAY=10; WARMUP=2; NPERM=256 ;;
  *) echo "[FAIL] unknown SNOWFL_VARIANT=${VARIANT}"; exit 1;;
esac
NPERM="${SNOWFL_NPERM:-$NPERM}"
REGROUP="${SNOWFL_REGROUP:-$REGROUP}"
MINSTAY="${SNOWFL_MINSTAY:-$MINSTAY}"
echo "[TUNE] variant=${VARIANT} n_perm=${NPERM} T_reg=${REGROUP} gamma=${SNOWFL_GAMMA:-0.99} perwidth_sbn=${SNOWFL_PERWIDTH_SBN:-0}"

: "${SNOWFL_SNIP_BUDGET:=global}"
: "${SNOWFL_SNIP_SALIENCY:=taylor_bn}"
: "${SNOWFL_SNIP_BUDGET_NORM:=0}"
: "${SNOWFL_SNIP_WARMUP:=10}"
: "${SNOWFL_SNIP_BUDGET_MINFRAC:=0.30}"
: "${SNOWFL_OWEN_HONOR_CLI_REGROUP:=1}"
: "${SNOWFL_SEED_LOADERS:=1}"
: "${SNOWFL_DEEP_COVER_MIN:=2}"
: "${SNOWFL_DEEP_COVER_LEGACY:=0}"
for _v in SNOWFL_SNIP_BUDGET SNOWFL_SNIP_SALIENCY SNOWFL_SNIP_BUDGET_NORM SNOWFL_SNIP_WARMUP \
          SNOWFL_SNIP_BUDGET_MINFRAC SNOWFL_OWEN_HONOR_CLI_REGROUP SNOWFL_SEED_LOADERS \
          SNOWFL_DEEP_COVER_MIN SNOWFL_DEEP_COVER_LEGACY; do
  export "${_v}"; export "APPTAINERENV_${_v}=${!_v}"
done
echo "[DEEP-COVER] MIN=${SNOWFL_DEEP_COVER_MIN} LEGACY=${SNOWFL_DEEP_COVER_LEGACY} (MIN>=1 REQUIRED whenever SNOWFL_OWEN_SELECT=1)"
for _v in SNOWFL_OWEN_UNIVERSAL SNOWFL_OWEN_ANTICONF SNOWFL_OWEN_EXPLOIT_PEREXIT \
          SNOWFL_OWEN_SELECT SNOWFL_OWEN_UCB_C SNOWFL_OWEN_AGE_CAP \
          SNOWFL_OWENSCHED SNOWFL_OWEN_DECOUPLE SNOWFL_OWEN_TEMP \
          SNOWFL_PERWIDTH_SBN SNOWFL_PERWIDTH_SBN_NARROW \
          SNOWFL_EVAL_SBN_POP SNOWFL_EVAL_SBN_POP_SRC SNOWFL_BN_SERVER_RECAL \
          SNOWFL_OWEN_REASSIGN SNOWFL_MAP_BEST SNOWFL_STRICT_EQ SNOWFL_NPERM SNOWFL_REGROUP \
          SNOWFL_SNIP_GRU_WARMUP_STEPS SNOWFL_GAMMA SNOWFL_EE SNOWFL_WIDTH SNOWFL_PRUNE \
          SNOWFL_PERTIER_LN SNOWFL_VIT_PERTIER_LN SNOWFL_GRU_HEAD_LN SNOWFL_NLAYERS SNOWFL_GRU_LN \
          SNOWFL_SERVER_EVAL_PERM SNOWFL_SNIP_BUDGET_TRUE; do
  [ -n "${!_v:-}" ] && { export "${_v}"; export "APPTAINERENV_${_v}=${!_v}"; }
done
echo "[BN-COMPONENT] SNOWFL_PERWIDTH_SBN=${SNOWFL_PERWIDTH_SBN:-0} (1 = BN component ON; REQUIRED for full SNOWFL on BN models)"
echo "[CONFIG] SNIP{BUDGET=$SNOWFL_SNIP_BUDGET SALIENCY=$SNOWFL_SNIP_SALIENCY NORM=$SNOWFL_SNIP_BUDGET_NORM WARMUP=$SNOWFL_SNIP_WARMUP MINFRAC=$SNOWFL_SNIP_BUDGET_MINFRAC} OWEN{honor_cli_regroup=$SNOWFL_OWEN_HONOR_CLI_REGROUP per_exit_floor_scale=${OWENFLOOR:-0.0} use_target=True} NOISE{seed_loaders=$SNOWFL_SEED_LOADERS}"

echo "[$(date '+%F %T')] LEAF ${DATASET} model=$( [ $DATASET = shakespeare ] && echo GRU || echo ResNet110 ) "\
"yaml=${YAML} ee=${EE} clients=${NUMCLIENTS} minfit=${MINFIT} nc=${NC} variant=${VARIANT} T=${NR} save=${SAVE}"

"${PYRUN[@]}" main.py "${YAML}" \
  app.run.num_rounds=${NR} app.run.test_every_n=10 \
  app.run.lr_decay_total_steps=${NR} app.run.save_every_n=10 \
  server.strategy.args.min_fit_clients=${MINFIT} \
  simulation.num_clients=${NUMCLIENTS} simulation.max_concurrent_clients=${MAXCONC} \
  data.args.reset=False vram=2000 wandb_args.mode=disabled \
  "app.args.pruning_mode=${SNOWFL_PRUNE:-${PRUNE}}" \
  "app.args.width_scaling=${SNOWFL_WIDTH:-${WDEF}}" \
  models.net.args.no_of_exits=4 \
  "models.net.args.ee_layer_locations=${EE}" \
  "${NETEXTRA[@]}" \
  app.args.training_loss=${SNOWFL_TLOSS:-inclusive} app.args.send_full_local_state=${SNOWFL_SF:-False} \
  app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular \
  app.args.static_bn=True seed=${SEED} \
  server.strategy.class=src.server.strategies.SNOWFLFedAvg \
  app.client.class=src.apps.clients.SNOWFLClassificationClient \
  app.class=src.apps.SNOWFLClassificationApp \
  server.strategy.args.bn_bootstrap=False server.strategy.args.bn_sync_every=0 \
  server.strategy.args.bn_on_regroup=False \
  server.strategy.args.bn_calib_source=val server.strategy.args.bn_calib_batches=64 \
  server.strategy.args.runtime_owen_schedule=${SNOWFL_OWENSCHED:-False} server.strategy.args.owen_agg_warmup=${SNOWFL_OWENW:-9999} \
  server.strategy.args.owen_decouple_schedule=${SNOWFL_OWEN_DECOUPLE:-True} \
  server.strategy.args.owen_clip_floor=${OWEN_FLOOR:-0.9} server.strategy.args.owen_clip_ceil=${OWEN_CEIL:-1.11} \
  server.strategy.args.per_exit_floor_scale=${SNOWFL_FLOOR_SCALE:-${OWENFLOOR:-0.0}} \
  server.strategy.valuation.class=src.server.strategies.valuations.OwenMC \
  server.strategy.valuation.args.model_name=net \
  server.strategy.valuation.args.num_classes=${NC} \
  server.strategy.valuation.args.similarity=cosine \
  server.strategy.valuation.args.aggressive_mode=False \
  server.strategy.valuation.args.use_target_in_shapley=${SNOWFL_USE_TARGET:-True} \
  server.strategy.valuation.args.gamma_schedule=const server.strategy.valuation.args.gamma=${SNOWFL_GAMMA:-0.99} \
  server.strategy.valuation.args.temp0=0.10 server.strategy.valuation.args.temp1=0.10 \
  server.strategy.valuation.args.beta0=1.8 server.strategy.valuation.args.beta1=2.2 \
  server.strategy.valuation.args.alpha=0.05 server.strategy.valuation.args.lam=0.02 \
  server.strategy.valuation.args.lam_schedule=off server.strategy.valuation.args.clip_min=0.00 \
  server.strategy.valuation.args.intra_mix_eps=0.00 server.strategy.valuation.args.normalize_round=False \
  server.strategy.valuation.args.additive_utility=False \
  server.strategy.valuation.args.stale_half_life=6 server.strategy.valuation.args.strict_equal_groups=${SNOWFL_STRICT_EQ:-False} \
  server.strategy.valuation.args.map_best_to_deepest=${SNOWFL_MAP_BEST:-False} server.strategy.valuation.args.neutral_value=1.0 \
  server.strategy.valuation.args.ema_decay=${SNOWFL_EMA:-${SNOWFL_EMA_DECAY:-0.85}} server.strategy.valuation.args.idle_ema=0.0 \
  server.strategy.valuation.args.regroup_every=${REGROUP} server.strategy.valuation.args.min_stay_rounds=${MINSTAY} \
  server.strategy.valuation.args.warmup_rounds=${WARMUP} server.strategy.valuation.args.n_perm=${NPERM} \
  server.strategy.valuation.args.regroup_freeze_after=${SNOWFL_FREEZE:-0} \
  ${SNOWFL_XARGS:-} \
  app.args.save_log_file="${SAVE}"

echo "[$(date '+%F %T')] LEAF ${DATASET} done -> ${SAVE}"
