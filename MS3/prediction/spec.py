"""Form specification for the 18 model inputs. Ranges and defaults come from the bundle (2003-2024 data, train medians);
only type, unit and help text are written here. grid_minus_quali is derived (grid - quali_pos) and never asked."""
import math

from .bundle import load_bundle

DERIVED = {"grid_minus_quali"}
BINARY = {"no_grid_slot", "home_race"}
INTEGER = {"grid", "field_size", "quali_pos", "drv_prior_races", "drv_pos_before", "con_pos_before", "round"}
# history features that are legitimately unknown (driver's first race, team's first race, round 1 / not yet in the standings);
# the model was trained with these as missing (median imputation + missing indicator), so an explicit unknown is passed as NaN
NULLABLE = {"drv_avg_finish_last5", "drv_podium_rate_last5", "con_avg_finish_last5", "con_podium_rate_last5",
            "con_mech_dnf_rate_last10", "drv_pos_before", "con_pos_before"}
DRIVER_FORM = {"drv_avg_finish_last5", "drv_podium_rate_last5"}

UNITS = {
    "grid": "grid position", "no_grid_slot": "yes/no", "field_size": "cars", "quali_pos": "qualifying position",
    "gap_to_pole_pct": "% slower than pole", "grid_minus_quali": "places",
    "drv_avg_finish_last5": "average position", "drv_podium_rate_last5": "share 0-1", "drv_prior_races": "races",
    "con_avg_finish_last5": "average position", "con_podium_rate_last5": "share 0-1",
    "con_mech_dnf_rate_last10": "share 0-1", "drv_pos_before": "championship position",
    "drv_pts_share_before": "share 0-1", "con_pos_before": "championship position", "con_pts_share_before": "share 0-1",
    "home_race": "yes/no", "round": "round number"}

HELP = {
    "grid": "Starting position on the grid (1 = pole). With no grid slot (pit-lane start), it is set to the field size.",
    "no_grid_slot": "1 if the driver had no grid slot (pit-lane start or no time), else 0.",
    "field_size": "Number of cars entered in the race.",
    "quali_pos": "Final qualifying position.",
    "gap_to_pole_pct": "Best qualifying lap compared with pole, in percent (0 = pole time).",
    "grid_minus_quali": "Grid position minus qualifying position (penalties). Computed, not entered.",
    "drv_avg_finish_last5": "Driver's average finishing position over his previous 5 races. Unknown = first race.",
    "drv_podium_rate_last5": "Share of the driver's previous 5 races finished on the podium. Unknown = first race.",
    "drv_prior_races": "Number of World Championship races the driver started before this one.",
    "con_avg_finish_last5": "Team's average finishing position over its previous 5 races. Unknown = no history.",
    "con_podium_rate_last5": "Share of podiums of the team over its previous 5 races. Unknown = no history.",
    "con_mech_dnf_rate_last10": "Share of the team's entries that retired for a mechanical reason in its previous 10 races. Unknown = no history.",
    "drv_pos_before": "Driver's championship position after the previous round. Unknown = round 1 / not yet classified.",
    "drv_pts_share_before": "Driver's share of all points scored so far this season (0 in round 1).",
    "con_pos_before": "Team's championship position after the previous round. Unknown = round 1 / not yet classified.",
    "con_pts_share_before": "Team's share of all points scored so far this season (0 in round 1).",
    "home_race": "1 if the race is in the driver's home country, else 0.",
    "round": "Round number of the race in its season."}


def floor1(x):
    return math.floor(x * 10 + 1e-9) / 10


def ceil1(x):
    return math.ceil(x * 10 - 1e-9) / 10


def field_spec():
    b = load_bundle()
    out = []
    for f in b.features:
        r = b.ranges.loc[f]
        group = next(g for g, fs in b.groups.items() if f in fs)
        typ = "binary" if f in BINARY else "int" if f in INTEGER else "float"
        out.append({"name": f, "group": group, "type": typ, "min": float(r["min"]), "max": float(r["max"]),
                    "min_shown": floor1(float(r["min"])), "max_shown": ceil1(float(r["max"])),
                    "unit": UNITS[f], "help": HELP[f], "default": float(r["train_median"]),
                    "derived": f in DERIVED, "nullable": f in NULLABLE})
    return out


def spec_by_name():
    return {s["name"]: s for s in field_spec()}


def input_fields():
    """The 17 fields a user enters (everything except the derived one)."""
    return [s for s in field_spec() if not s["derived"]]


def apply_no_grid_slot(values):
    """No grid slot -> grid = field size (MS1 rule)."""
    v = dict(values)
    if v.get("no_grid_slot") == 1 and v.get("field_size") is not None:
        v["grid"] = v["field_size"]
    return v
