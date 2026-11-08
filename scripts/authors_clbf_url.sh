#!/usr/bin/env bash
# Runs INSIDE the authors' `cascaded-lbf` Docker image, in /workspace = their repo
# (github.com/atsukisato/CascadedLBF @ 5927949). URL dataset only, the authors' protocol:
# their preprocessing, split (10k test negatives, 90/10 train/val), XGBoost (eta 0.3, 100 rounds),
# F in {0.1 ... 0.001}, lambda = 1, plus a lambda sweep at F = 0.001 (max_depth 4).
# Launched by scripts/authors_clbf_docker.sh.
set -euo pipefail
cd /workspace
B=./experiment/build
P=data/url/preprocessed
JOBS=${JOBS:-6}

if [ ! -f $P/X_test.csv ]; then
  python3 experiment/preprocess/url_preprocess.py
fi

if [ ! -f thirdparty/xgboost/lib/libxgboost.so ]; then
  (mkdir -p thirdparty/xgboost/build && cd thirdparty/xgboost/build && cmake .. -GNinja && ninja -j "$JOBS")
fi
if [ ! -x $B/test_clbf ]; then
  (mkdir -p experiment/build && cd experiment/build && cmake .. -GNinja && ninja -j "$JOBS")
fi

[ -f $P/all_pos_key.bin ] || $B/csv2bin -k $P/all_pos_key.csv -x $P/all_pos_X.csv
for s in train val test; do
  [ -f $P/X_${s}_key.bin ] || $B/csv2bin -k $P/X_${s}_key.csv -x $P/X_${s}.csv -y $P/y_${s}.csv
done

for d in 2 4 8; do
  out=models/url/xgboost/max_depth_${d}_num_boost_round_100_eta_03
  if [ ! -f $out/info.json ]; then
    mkdir -p $out
    $B/train_xgboost -x $P/X_train.bin -y $P/y_train.bin -o $out -d $d -r 100 -e 0.3
  fi
done

FS="0.1 0.05 0.02 0.01 0.005 0.002 0.001"
test_args="-k $P/X_test_key.bin -x $P/X_test.bin -y $P/y_test.bin -p 0.0 -q 10000"
val_args="-p $P/all_pos_key.bin -q $P/all_pos_X.bin -k $P/X_val_key.bin -x $P/X_val.bin -y $P/y_val.bin"

for F in $FS; do
  Fs=$(echo $F | sed 's/\.//g')
  m=models/url/bloom/F_$Fs; mkdir -p $m results/url/bloom/F_$Fs
  $B/construct_bloom -p $P/all_pos_key.bin -k $P/X_train_key.bin -y $P/y_train.bin -o $m -f $F
  $B/test_bloom -k $P/X_test_key.bin -y $P/y_test.bin -m $m -o results/url/bloom/F_$Fs -p 0.0 -q 10000
done

for d in 2 4 8; do
  t=max_depth_${d}_num_boost_round_100_eta_03
  for F in $FS; do
    Fs=$(echo $F | sed 's/\.//g')
    m=models/url/plbf/$t/F_$Fs; mkdir -p $m results/url/plbf/$t/F_$Fs
    $B/construct_plbf $val_args -t models/url/xgboost/$t -m xgboost -o $m -f $F
    $B/test_plbf $test_args -m $m -o results/url/plbf/$t/F_$Fs
    for lam in 1.0; do
      c=models/url/clbf/$t/F_${Fs}_mu_00_lambda_$(echo $lam | sed 's/\.//g'); mkdir -p $c
      $B/construct_clbf $val_args -t models/url/xgboost/$t -m xgboost -o $c -f $F -l $lam -u 0.0
      r=results/url/clbf/$t/F_${Fs}_mu_00_lambda_$(echo $lam | sed 's/\.//g'); mkdir -p $r
      $B/test_clbf $test_args -m $c -o $r
    done
  done
done

t=max_depth_4_num_boost_round_100_eta_03
for lam in 0.0 0.5 0.9 0.99 0.999; do
  ls=$(echo $lam | sed 's/\.//g')
  c=models/url/clbf/$t/F_0001_mu_00_lambda_$ls; mkdir -p $c
  $B/construct_clbf $val_args -t models/url/xgboost/$t -m xgboost -o $c -f 0.001 -l $lam -u 0.0
  r=results/url/clbf/$t/F_0001_mu_00_lambda_$ls; mkdir -p $r
  $B/test_clbf $test_args -m $c -o $r
done
echo "AUTHORS_PIPELINE_DONE"
