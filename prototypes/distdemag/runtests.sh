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

# distreal: compare with the one-GPU mumax-plus stray field (needs the
# distreal binary next to the given distconv binary, see README.md)
real=$(dirname "$bin")/distreal
if [ -x "$real" ]; then
  for a in '1 32 16 8' '4 32 16 8' '3 64 64 1' '4 101 30 1' '7 12 7 2' '4 32 16 8 20 24 4' \
           '3 20 12 1 16 9 1' '5 9 2 2 3 5 7' '4 32 16 8 pbc' '3 20 12 1 16 9 1 pbc'; do
    set -- $a; p=$1; shift
    line=$(mpirun --oversubscribe -np $p $real "$@" 2>&1 | grep -E '^src')
    line=${line:-CRASH: distreal -np $p $*}
    echo "$line"
    [[ $line == *" OK "* ]] || badReal=$((badReal + 1))
  done
  echo "${badReal:-0} distreal runs not OK"
fi
[ "${bad:-0}" = 0 ] && [ "${badReal:-0}" = 0 ]
