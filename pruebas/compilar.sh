#!/bin/sh
cd "$(dirname "$0")" && g++ -std=c++17 -O2 -Wall -Wno-misleading-indentation -shared -fPIC -I../Nucleo/include -I../Nucleo -I../Nucleo/terceros ../Nucleo/*.cpp ../Nucleo/terceros/*.cpp dibujar.cpp -o libmolde.so
