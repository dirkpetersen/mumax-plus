#!/bin/bash
# usage: runtests.sh <binary>; runs the prototype test set in ref, delta and corner
# mode and prints one line per run, or CRASH. Exits 1 if any run is not OK.
bin=$1
for a in '4 32 16 8 2' '7 12 7 2 2' '4 32 16 8 2 20 24 4' '3 101 30 1 2 50 40 1' \
         '2 9 2 2 2 3 5 7' '5 60 30 3 2 7 5 1' '2 2 3 2 2' '1 1 1 1 2' '2 3 2 1 2 1 3 2' \
         '3 3 3 3 2' '2 1 2 1 2 2 2 2' \
         '4 32 16 8 2 20 24 4 skew' '3 101 30 1 2 50 40 1 skew' '2 9 2 2 2 3 5 7 skew' \
         '5 2 3 2 2' '6 8 3 1 2 8 3 1 skew' '4 1 1 1 2' '2 1 4 3 2' '3 8 1 4 2'; do
  set -- $a; p=$1; size="$2 $3 $4"; shift 4
  for mode in ref delta corner; do
    line=$(mpirun --oversubscribe -np $p $bin $size $mode "$@" 2>&1 | grep -E '^src')
    line=${line:-CRASH: -np $p $size $mode $*}
    echo "$line"
    [[ $line == *" OK "* ]] || bad=$((bad + 1))
  done
done
echo "${bad:-0} runs not OK"
[ "${bad:-0}" = 0 ]
