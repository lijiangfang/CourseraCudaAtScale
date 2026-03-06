#!/usr/bin/env bash
files="n01440764_tench.JPEG,n01491361_tiger_shark.JPEG"
make run ARGS="-inputD ./inputs -outputD ./outputs -files $files"