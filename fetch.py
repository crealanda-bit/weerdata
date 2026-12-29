# Haalt de nieuwste ECMWF-run op en maakt kleine bestandjes voor de kaart.
import json, os, time, urllib.request
import numpy as np

SITE = os.environ.get("SITE", "")
NOORD, ZUID, WEST, OOST = 80, 20, -80, 40   # kaartgebied, om de 1 graad

def pak(msl_pa, gh_m):
    """Int16: eerst luchtdruk (hPa x10), daarna 500 hPa-hoogte (dam x10)."""
    a = np.round(msl_pa / 10).astype("<i2")
    b = np.round(gh_m).astype("<i2")
    return a.tobytes() + b.tobytes()

def gebied(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    da = da.sel(latitude=slice(NOORD, ZUID), longitude=slice(WEST, OOST))
    return da.isel(latitude=slice(0, None, 4), longitude=slice(0, None, 4))

BRONNEN = ("google", "azure", "ecmwf", "aws")

def main():
    """Probeert de bronnen om de beurt, zodat een storing bij een ervan niet ophoudt."""
    from ecmwf.opendata import Client
    for bron in BRONNEN:
        try:
            print("Bron:", bron, flush=True)
            return haal(Client(source=bron, maximum_retries=3, retry_after=15))
        except Exception as e:
            print("Mislukt bij", bron, "-", e, flush=True)
    raise SystemExit("Geen enkele bron werkte")

def haal(c):
    import xarray as xr

    # nieuwste run waarvan ook de laatste stap er al is
    run = c.latest(type="fc", step=144, param="msl")
    naam = run.strftime("%Y-%m-%dT%H:00Z")
    if run.hour in (0, 12):
        lang = c.latest(type="fc", step=240, param="msl")
        stappen = list(range(0, 145, 3))
        if lang == run:
            stappen += list(range(150, 241, 6))
    else:
        stappen = list(range(0, 145, 3))

    try:
        url = f"{SITE}/index.json?t={int(time.time())}"
        oud = json.load(urllib.request.urlopen(url, timeout=20))
        if oud["run"] == naam and len(oud["stappen"]) >= len(stappen):
            print("Geen nieuwe run:", naam)
            return False
    except Exception as e:
        print("Nog geen eerdere gegevens:", e)

    basis = dict(date=run.strftime("%Y%m%d"), time=run.hour, type="fc", step=stappen)
    c.retrieve(**basis, param="msl", target="msl.grib2")
    c.retrieve(**basis, param="gh", levtype="pl", levelist=500, target="gh.grib2")

    opt = {"indexpath": ""}
    msl = gebied(xr.open_dataset("msl.grib2", engine="cfgrib", backend_kwargs=opt)["msl"])
    gh = gebied(xr.open_dataset("gh.grib2", engine="cfgrib", backend_kwargs=opt)["gh"])

    os.makedirs("site", exist_ok=True)
    for i, s in enumerate(stappen):
        with open(f"site/{s:03d}.bin", "wb") as f:
            f.write(pak(msl.isel(step=i).values, gh.isel(step=i).values))

    binnen = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    info = dict(run=naam, binnen=binnen, stappen=stappen,
                lat=[float(x) for x in msl.latitude.values[[0, -1]]],
                lon=[float(x) for x in msl.longitude.values[[0, -1]]],
                ny=msl.sizes["latitude"], nx=msl.sizes["longitude"])
    with open("site/index.json", "w") as f:
        json.dump(info, f)
    with open("site/index.html", "w") as f:
        f.write(f'<meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                f"<h2>ECMWF</h2><p>Run: {naam}<br>Binnen: {binnen} (UTC)</p>")
    print("Klaar:", naam, len(stappen), "stappen")
    return True

if __name__ == "__main__":
    nieuw = main()
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.write(f"nieuw={'ja' if nieuw else 'nee'}\n")
