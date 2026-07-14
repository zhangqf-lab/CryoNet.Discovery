#!/bin/bash
ABS_PATH=$(realpath "$1")
echo "Input map: ${ABS_PATH}/${2}"

cd ./code/DensityTower/
python inference.py $ABS_PATH $2

str=(${2//./ })
cd ../search/
python search.py --database=$3 --input=${str[0]}
