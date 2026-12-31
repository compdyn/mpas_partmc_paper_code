"""CAMS EAC4 oxidants for every month of 2022 (prescribed O3 and H2O2, inputs/make_ox.py).

  python get_eac4_year.py ox              -> eac4_ox_2022_01_12.nc (monthly means: ozone, geopotential)
  python get_eac4_year.py h2o2 MM         -> eac4_h2o2_MM.nc (analyses at 00 and 12 UTC on days 1, 8, 15, 22)

The EAC4 monthly product has no H2O2, so its monthly mean is the mean of 8 analyses
(inputs/merge_eac4_h2o2.py). Needs ~/.cdsapirc for the Atmosphere Data Store.
"""
import os
import sys

import cdsapi

LEV = ["1", "2", "3", "5", "7", "10", "20", "30", "50", "70", "100", "150", "200", "250", "300", "400",
       "500", "600", "700", "800", "850", "900", "925", "950", "1000"]
c = cdsapi.Client()
if sys.argv[1] == "ox":
    out = "eac4_ox_2022_01_12.nc"
    if not os.path.exists(out):
        c.retrieve("cams-global-reanalysis-eac4-monthly", {
            "product_type": "monthly_mean", "year": ["2022"], "month": ["%02d" % m for m in range(1, 13)],
            "pressure_level": LEV, "variable": ["ozone", "geopotential"], "data_format": "netcdf"}, out)
else:
    mo = sys.argv[2]
    out = "eac4_h2o2_%s.nc" % mo
    if not os.path.exists(out):
        c.retrieve("cams-global-reanalysis-eac4", {
            "date": ["2022-%s-%02d" % (mo, d) for d in (1, 8, 15, 22)], "time": ["00:00", "12:00"],
            "pressure_level": LEV, "variable": ["hydrogen_peroxide"], "grid": ["0.75", "0.75"],
            "data_format": "netcdf"}, out)
