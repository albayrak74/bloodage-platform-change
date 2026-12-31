#!/bin/bash
# G5 v22: downloads the public NHANES files used by v22_dataset.py (demographics, biochemistry, complete blood count)
B=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
g(){ [ -s $2.xpt ] || curl -sSf --retry 3 -m 300 -o $2.xpt $B/$1/DataFiles/$2.xpt || echo FAIL $2; }
for f in DEMO LAB18 LAB25; do g 1999 $f; done
for f in DEMO_B L40_B L25_B; do g 2001 $f; done
for f in DEMO_C L40_C L25_C; do g 2003 $f; done
y=2005; for s in D E F G H I J; do for f in DEMO BIOPRO CBC; do g $y ${f}_$s; done; y=$((y+2)); done
for f in P_DEMO P_BIOPRO P_CBC; do g 2017 $f; done
for f in DEMO_L BIOPRO_L CBC_L; do g 2021 $f; done
[ -s NHANES_1999_2000_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_1999_2000_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_1999_2000_MORT_2019_PUBLIC.dat || echo FAIL NHANES_1999_2000_MORT_2019_PUBLIC.dat
[ -s NHANES_2001_2002_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2001_2002_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2001_2002_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2001_2002_MORT_2019_PUBLIC.dat
[ -s NHANES_2003_2004_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2003_2004_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2003_2004_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2003_2004_MORT_2019_PUBLIC.dat
[ -s NHANES_2005_2006_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2005_2006_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2005_2006_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2005_2006_MORT_2019_PUBLIC.dat
[ -s NHANES_2007_2008_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2007_2008_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2007_2008_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2007_2008_MORT_2019_PUBLIC.dat
[ -s NHANES_2009_2010_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2009_2010_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2009_2010_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2009_2010_MORT_2019_PUBLIC.dat
[ -s NHANES_2011_2012_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2011_2012_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2011_2012_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2011_2012_MORT_2019_PUBLIC.dat
[ -s NHANES_2013_2014_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2013_2014_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2013_2014_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2013_2014_MORT_2019_PUBLIC.dat
[ -s NHANES_2015_2016_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2015_2016_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2015_2016_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2015_2016_MORT_2019_PUBLIC.dat
[ -s NHANES_2017_2018_MORT_2019_PUBLIC.dat ] || curl -sSf --retry 3 -o NHANES_2017_2018_MORT_2019_PUBLIC.dat https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2017_2018_MORT_2019_PUBLIC.dat || echo FAIL NHANES_2017_2018_MORT_2019_PUBLIC.dat
