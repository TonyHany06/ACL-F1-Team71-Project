"""Library of parameterised Cypher templates over the unchanged Milestone 2 schema.

Schema (Milestone 2, not modified):
  (Race)-[:AT_CIRCUIT]->(Circuit)        (Race)-[:IN_SEASON]->(Season)
  (Result)-[:FOR_RACE]->(Race)           (Result)-[:BY_DRIVER]->(Driver)
  (Result)-[:FOR_CONSTRUCTOR]->(Constructor)   (Result)-[:HAS_STATUS]->(Status)
  (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)
  (PitStop)-[:FOR_RACE]->(Race)          (PitStop)-[:BY_DRIVER]->(Driver)

Rules followed by every template:
  * values only enter through $parameters (IDs and years), never by string concatenation;
  * every template ends with LIMIT or an aggregation, so the context given to the language model stays small;
  * columns are named;
  * optional filters are written as ($p IS NULL OR ...), so one template answers many questions.
"""
from dataclasses import dataclass, field

DRIVER_NAME = "d.forename + ' ' + d.surname"
YEARS = "($year_from IS NULL OR {s}.year >= $year_from) AND ($year_to IS NULL OR {s}.year <= $year_to)"
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"


@dataclass
class Template:
    id: str
    intent: str
    description: str
    cypher: str
    required: list
    optional: list = field(default_factory=list)
    graph_cypher: str = None          # returns paths p, for the subgraph drawing (graphical results only)
    scope: str = ""                   # what the figures cover and exclude: passed to the language model
    hops: int = 1


T = {}


def add(t):
    T[t.id] = t


# ------------------------------------------------------------------ driver performance
add(Template(
    "driver_stats", "driver_performance",
    "Totals for one driver, optionally limited to a season range and/or one circuit.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS.format(s='s')} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
WITH d, count(DISTINCT ra) AS races, sum(r.points) AS points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(CASE WHEN r.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole,
     toFloat(sum(r.positionOrder)) / count(r) AS avg_finish, min(r.position) AS best_finish,
     min(s.year) AS first_season, max(s.year) AS last_season,
     collect(DISTINCT ci.circuit_name)[0..1] AS circuits
RETURN {DRIVER_NAME} AS driver, races, points, wins, podiums, starts_from_pole,
       round(avg_finish * 100) / 100 AS avg_finish_position, best_finish, first_season, last_season,
       CASE WHEN $circuit_id IS NULL THEN 'all circuits' ELSE circuits[0] END AS circuit""",
    required=["driver_id"], optional=["year_from", "year_to", "circuit_id"], hops=3,
    scope="Counts come from race results only (no sprint races). A win is position 1, a podium is position 1-3. "
          "Points are summed race-result points and can differ from official championship totals "
          "(dropped scores before 1991, shared drives). avg_finish_position uses the classified finishing order "
          "including retirements."))

add(Template(
    "driver_wins", "driver_performance",
    "When a driver won: number of wins, first and last win, and the seasons of the wins, optionally at one circuit.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})
OPTIONAL MATCH (cf:Circuit {{circuitId: $circuit_id}})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season),
               (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS.format(s='s')} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
WITH d, cf, s.year AS yr, count(DISTINCT ra) AS n
ORDER BY yr ASC
WITH d, cf, sum(n) AS wins, min(yr) AS first_win, max(yr) AS last_win, collect(yr) AS win_years
RETURN {DRIVER_NAME} AS driver, coalesce(cf.circuit_name, 'all circuits') AS circuit,
       wins, first_win, last_win, win_years""",
    required=["driver_id"], optional=["year_from", "year_to", "circuit_id"], hops=3,
    graph_cypher=f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS.format(s='s')} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
WITH d, r, ra, ci ORDER BY ra.date DESC LIMIT 5
MATCH p = (d)<-[:BY_DRIVER]-(r)-[:FOR_RACE]->(ra)-[:AT_CIRCUIT]->(ci)
RETURN [p] AS paths""",
    scope="Wins are race results with position 1 (no sprint races). win_years lists each season with a win once, in "
          "order (a driver who won twice in a season shows it once while wins counts both). wins = 0 (and no years) means "
          "no wins in the selected period. The subgraph shows the 5 most recent wins."))

# ------------------------------------------------------------------ constructor performance
add(Template(
    "constructor_stats", "constructor_performance",
    "Totals and reliability for one constructor over a season range.",
    f"""MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, count(DISTINCT ra) AS races, count(r) AS entries, sum(r.points) AS points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified,
     min(s.year) AS first_season, max(s.year) AS last_season
RETURN c.constructor_name AS constructor, races, entries, points, wins, podiums, classified,
       round(toFloat(classified) / entries * 1000) / 1000 AS reliability, first_season, last_season""",
    required=["constructor_id"], optional=["year_from", "year_to"], hops=3,
    scope="One entry = one car in one race. Reliability = share of entries that were classified (status 'Finished' "
          "or '+N Laps'), the same rule as Milestone 2. Points are summed race-result points (no sprints) and can "
          "differ from official constructor championship totals."))

# ------------------------------------------------------------------ head to head
H2H_RETURN = """RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b, {team} AS team,
       shared_races, a_ahead AS driver_a_finished_ahead, b_ahead AS driver_b_finished_ahead,
       a_points AS driver_a_points, b_points AS driver_b_points, first_season, last_season
ORDER BY shared_races DESC LIMIT 10"""

add(Template(
    "h2h_teammates", "head_to_head",
    "Two drivers in the races where they drove for the same constructor.",
    f"""MATCH (a:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(ra_:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {{driverId: $driver2_id}})
MATCH (ra_)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND {YEARS.format(s='race')}
WITH a, b, c, count(DISTINCT race) AS shared_races,
     sum(CASE WHEN ra_.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
     sum(CASE WHEN rb.positionOrder < ra_.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
     sum(ra_.points) AS a_points, sum(rb.points) AS b_points, min(race.year) AS first_season, max(race.year) AS last_season
{H2H_RETURN.format(team='c.constructor_name')}""",
    required=["driver_id", "driver2_id"], optional=["constructor_id", "year_from", "year_to"], hops=4,
    graph_cypher=f"""MATCH (a:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(ra_:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {{driverId: $driver2_id}})
MATCH (ra_)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND {YEARS.format(s='race')}
WITH a, b, ra_, rb, race, c ORDER BY race.date DESC LIMIT 3
MATCH p1 = (a)<-[:BY_DRIVER]-(ra_)-[:FOR_RACE]->(race)
MATCH p2 = (b)<-[:BY_DRIVER]-(rb)-[:FOR_RACE]->(race)
MATCH p3 = (ra_)-[:FOR_CONSTRUCTOR]->(c)
MATCH p4 = (rb)-[:FOR_CONSTRUCTOR]->(c)
RETURN [p1, p2, p3, p4] AS paths""",
    scope="Only races both drivers started for the same constructor. 'Finished ahead' compares the classified "
          "finishing order (positionOrder), so retirements count as finishing behind. The subgraph shows the 3 most "
          "recent shared races only."))

add(Template(
    "h2h_any", "head_to_head",
    "Two drivers in every race they both started, whatever their teams (used when they were never teammates).",
    f"""MATCH (a:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(ra_:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {{driverId: $driver2_id}})
WHERE {YEARS.format(s='race')}
WITH a, b, count(DISTINCT race) AS shared_races,
     sum(CASE WHEN ra_.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
     sum(CASE WHEN rb.positionOrder < ra_.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
     sum(ra_.points) AS a_points, sum(rb.points) AS b_points, min(race.year) AS first_season, max(race.year) AS last_season
{H2H_RETURN.format(team="'different or any teams'")}""",
    required=["driver_id", "driver2_id"], optional=["year_from", "year_to"], hops=3,
    scope="All races both drivers started, on any team (they were not teammates in the selected period). "
          "'Finished ahead' uses the classified finishing order."))

# ------------------------------------------------------------------ race result
add(Template(
    "race_result", "race_result",
    "Finishing order of one race (top 10), or one driver's result in it.",
    """MATCH (ci:Circuit)<-[:AT_CIRCUIT]-(ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
RETURN ra.year AS season, ra.name AS race, toString(ra.date) AS date, ci.circuit_name AS circuit,
       r.positionOrder AS finish_order, r.positionText AS position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, r.grid AS grid, r.points AS points, st.status AS status,
       r.fastestLap AS fastest_lap_lap, r.rank AS fastest_lap_rank, r.fastestLapTime AS fastest_lap_time,
       r.fastestLapSpeed AS fastest_lap_speed
ORDER BY r.positionOrder ASC LIMIT 10""",
    required=["race_id"], optional=["driver_id"], hops=2,
    graph_cypher="""MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE ($driver_id IS NULL AND r.positionOrder <= 3) OR d.driverId = $driver_id
MATCH p1 = (d)<-[:BY_DRIVER]-(r)-[:FOR_RACE]->(ra)-[:AT_CIRCUIT]->(:Circuit)
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(:Constructor)
MATCH p3 = (ra)-[:IN_SEASON]->(:Season)
RETURN [p1, p2, p3] AS paths LIMIT 3""",
    scope="Race-result data only. position 'R' means retired, 'D' disqualified, 'W' withdrew, 'N' not classified. "
          "grid 0 means the car started from the pit lane or had no grid slot. fastest_lap_* columns (the lap on which "
          "the driver's fastest lap was set, its rank among all drivers, time and average speed in km/h) exist from "
          "2004 onwards and are empty before; rank 1 = the race's fastest lap; rank 0 means the driver has no recorded fastest lap."))

add(Template(
    "race_fastest_lap", "race_result",
    "The drivers with the fastest laps of one race (ranks 1-3).",
    """MATCH (ci:Circuit)<-[:AT_CIRCUIT]-(ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.rank >= 1 AND r.rank <= 3 AND ($driver_id IS NULL OR d.driverId = $driver_id)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.year AS season, ra.name AS race, r.rank AS fastest_lap_rank, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, r.fastestLapTime AS fastest_lap_time, r.fastestLapSpeed AS fastest_lap_speed,
       r.fastestLap AS fastest_lap_lap
ORDER BY r.rank ASC LIMIT 3""",
    required=["race_id"], optional=["driver_id"], hops=2,
    scope="Fastest-lap data exists from 2004 onwards (no rows before); drivers with no recorded lap (rank 0) are left out. rank 1 is the fastest lap of the race. Speeds are "
          "average km/h over that lap; the time is the lap time. Ranks come from the results data, not from lap-by-lap timing."))

# ------------------------------------------------------------------ circuit facts
add(Template(
    "circuit_info", "circuit_facts",
    "Location and race history of one circuit.",
    f"""MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
WITH ci, count(ra) AS races_held, min(s.year) AS first_season, max(s.year) AS last_season, collect(DISTINCT ra.name) AS names
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       races_held, first_season, last_season, names[0..5] AS grand_prix_names""",
    required=["circuit_id"], optional=["year_from", "year_to"], hops=2,
    scope="Counts World Championship races in the dataset (1950-2024) held at this circuit."))

add(Template(
    "circuit_winners", "circuit_facts",
    "Drivers with the most wins at one circuit.",
    f"""MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS.format(s='ra')}
WITH ci, d, count(DISTINCT ra) AS wins, max(ra.year) AS last_win
RETURN ci.circuit_name AS circuit, {DRIVER_NAME} AS driver, wins, last_win
ORDER BY wins DESC, last_win DESC LIMIT 5""",
    required=["circuit_id"], optional=["year_from", "year_to"], hops=3,
    graph_cypher=f"""MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS.format(s='ra')}
WITH ci, ra, r, d ORDER BY ra.date DESC LIMIT 5
MATCH p = (ci)<-[:AT_CIRCUIT]-(ra)<-[:FOR_RACE]-(r)-[:BY_DRIVER]->(d)
RETURN [p] AS paths""",
    scope="Top 5 winners at the circuit. The subgraph shows the 5 most recent wins there."))

add(Template(
    "race_laps", "circuit_facts",
    "Number of laps of one race (the laps completed by the winner) with the winner and the winner's race time.",
    """MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result {position: 1})-[:BY_DRIVER]->(d:Driver)
RETURN ra.year AS season, ra.name AS race, max(r.laps) AS laps,
       collect(d.forename + ' ' + d.surname) AS winner, max(r.time) AS winner_race_time LIMIT 1""",
    required=["race_id"], hops=2,
    graph_cypher="""MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result {position: 1})-[:BY_DRIVER]->(d:Driver)
MATCH p = (d)<-[:BY_DRIVER]-(r)-[:FOR_RACE]->(ra)-[:AT_CIRCUIT]->(:Circuit)
RETURN [p] AS paths LIMIT 2""",
    scope="laps = the laps completed by the winner, counted in laps, which can be fewer than the scheduled distance "
          "(the data lists 1 lap for the 2021 Belgian Grand Prix). It is not laps led, laps behind a safety "
          "car or the length of the track. winner_race_time is hours:minutes:seconds. "
          "More than one winner is listed only for the few 1950s races with a shared car."))

# ------------------------------------------------------------------ qualifying and grid
add(Template(
    "quali_race", "qualifying_grid",
    "Qualifying order of one race (top 10), or one driver's qualifying in it.",
    """MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.year AS season, ra.name AS race, q.position AS qualifying_position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, q.q1 AS q1, q.q2 AS q2, q.q3 AS q3
ORDER BY q.position ASC LIMIT 10""",
    required=["race_id"], optional=["driver_id"], hops=2,
    graph_cypher="""MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE ($driver_id IS NULL AND q.position <= 3) OR d.driverId = $driver_id
MATCH p1 = (d)<-[:BY_DRIVER]-(q)-[:FOR_RACE]->(ra)
MATCH p2 = (q)-[:FOR_CONSTRUCTOR]->(:Constructor)
RETURN [p1, p2] AS paths LIMIT 3""",
    scope="Qualifying classification (qualifying_position 1 = pole). Qualifying data exists from 1994; "
          "Q2/Q3 sessions exist from 2006 (null before)."))

add(Template(
    "grid_gains", "qualifying_grid",
    "Places gained from the starting grid to the finish in one race.",
    """MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, r.grid AS grid,
       r.position AS finish, r.grid - r.position AS places_gained
ORDER BY places_gained DESC, finish ASC LIMIT 5""",
    required=["race_id"], optional=["driver_id"], hops=2,
    scope="Only classified finishers that started from a grid slot (grid > 0). places_gained = grid - finish."))

add(Template(
    "quali_driver", "qualifying_grid",
    "One driver's qualifying record: poles, Q3 appearances, average qualifying position.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS.format(s='s')} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
WITH d, count(q) AS sessions, sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS poles,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
     toFloat(sum(q.position)) / count(q) AS avg_q, min(q.position) AS best_qualifying,
     min(s.year) AS first_season, max(s.year) AS last_season
RETURN {DRIVER_NAME} AS driver, sessions, poles, q3_appearances, round(avg_q * 100) / 100 AS avg_qualifying_position,
       best_qualifying, first_season, last_season""",
    required=["driver_id"], optional=["year_from", "year_to", "circuit_id"], hops=3,
    scope="From the qualifying table (1994 onwards). A pole = qualifying position 1 (grid penalties not applied). "
          "Q3 exists from 2006; a Q3 appearance = a recorded Q3 time."))

add(Template(
    "quali_season_poles", "qualifying_grid",
    "Drivers with the most pole positions in a season range.",
    f"""MATCH (q:Qualifying {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (q)-[:BY_DRIVER]->(d:Driver)
WITH d, count(q) AS poles, min(s.year) AS first_season, max(s.year) AS last_season
RETURN {DRIVER_NAME} AS driver, poles, first_season, last_season
ORDER BY poles DESC, driver ASC LIMIT 5""",
    required=["year_from"], optional=["year_to"], hops=3,
    scope="Pole = qualifying position 1 in the qualifying table (1994 onwards); grid penalties are not applied."))

# ------------------------------------------------------------------ pit stops
add(Template(
    "pit_race", "pit_stops",
    "Pit stops in one race per driver: number of stops, fastest and average stop.",
    """MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id
WITH ra, d, count(p) AS stops, min(p.milliseconds) AS fastest_ms, avg(p.milliseconds) AS avg_ms
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, stops,
       round(fastest_ms) / 1000.0 AS fastest_stop_seconds, round(avg_ms) / 1000.0 AS average_stop_seconds
ORDER BY fastest_ms ASC LIMIT 10""",
    required=["race_id"], optional=["driver_id"], hops=2,
    graph_cypher="""MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id
WITH ra, p, d ORDER BY p.milliseconds ASC LIMIT 4
MATCH path = (d)<-[:BY_DRIVER]-(p)-[:FOR_RACE]->(ra)
RETURN [path] AS paths""",
    scope="Pit-stop data exists from 2011. A stop's time is the total time in the pit lane (entry to exit), not the "
          "stationary time. Very long stops (red flags) are included in averages."))

add(Template(
    "pit_driver", "pit_stops",
    "One driver's pit stops over a season range: races with stops, total and average stops, fastest stop.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
WITH d, ra, count(p) AS stops, min(p.milliseconds) AS fastest_ms
WITH d, count(ra) AS races_with_stops, sum(stops) AS total_stops, avg(stops) AS avg_stops, min(fastest_ms) AS fastest_ms,
     min(ra.year) AS first_season, max(ra.year) AS last_season
RETURN {DRIVER_NAME} AS driver, races_with_stops, total_stops, round(avg_stops * 100) / 100 AS average_stops_per_race,
       round(fastest_ms) / 1000.0 AS fastest_stop_seconds, first_season, last_season""",
    required=["driver_id"], optional=["year_from", "year_to"], hops=3,
    scope="Pit-stop data exists from 2011. Times are total pit-lane times. Races without a recorded stop are not counted."))

add(Template(
    "pit_average", "pit_stops",
    "Average pit-stop time of one driver or one constructor over a season range (optionally at one circuit).",
    f"""MATCH (p:PitStop)-[:BY_DRIVER]->(d:Driver), (p)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)<-[:FOR_RACE]-(re:Result)-[:BY_DRIVER]->(d)
MATCH (re)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ($driver_id IS NOT NULL OR $constructor_id IS NOT NULL) AND ($driver_id IS NULL OR d.driverId = $driver_id)
  AND ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND {YEARS.format(s='s')}
WITH collect(DISTINCT {DRIVER_NAME})[0..10] AS drivers, collect(DISTINCT c.constructor_name)[0..5] AS constructors,
     count(DISTINCT ra) AS races, count(p) AS stops,
     sum(CASE WHEN p.milliseconds >= 120000 THEN 1 ELSE 0 END) AS long_stops,
     avg(CASE WHEN p.milliseconds < 120000 THEN p.milliseconds END) AS avg_ms,
     percentileCont(p.milliseconds, 0.5) AS med_ms, min(s.year) AS first_season, max(s.year) AS last_season
WHERE stops > 0
RETURN drivers, constructors, races, stops AS stops_recorded, long_stops AS long_stops_left_out,
       round(avg_ms) / 1000.0 AS average_stop_seconds, round(med_ms) / 1000.0 AS median_stop_seconds_all_stops,
       first_season, last_season LIMIT 1""",
    required=[], optional=["driver_id", "constructor_id", "circuit_id", "year_from", "year_to"], hops=4,
    scope="average_stop_seconds is in seconds: the total time in the pit lane (entry to exit), not the stationary time. "
          "Pit-stop data exists from 2011. Stops of 2 minutes or more (long_stops_left_out, almost all of them red-flag "
          "stops) are left out of the average and counted separately; median_stop_seconds_all_stops is the median of all "
          "stops, long ones included. Needs a driver or a team: a named driver and team together means that driver's "
          "stops for that team."))

# ------------------------------------------------------------------ season standings
add(Template(
    "season_drivers", "season_standings",
    "Driver ranking of a season by summed race points (top 10).",
    """MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year_from})
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH d, sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums, count(DISTINCT ra) AS races
RETURN d.forename + ' ' + d.surname AS driver, points, wins, podiums, races
ORDER BY points DESC, wins DESC, driver ASC LIMIT 10""",
    required=["year_from"], hops=3,
    scope="Ranking by summed race-result points of that season (no sprint points, no dropped scores), so it can "
          "differ from the official championship. Top 10 only."))

add(Template(
    "season_constructors", "season_standings",
    "Constructor ranking of a season by summed race points (top 10).",
    """MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year_from})
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH c, sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins, count(r) AS entries
RETURN c.constructor_name AS constructor, points, wins, entries
ORDER BY points DESC, wins DESC, constructor ASC LIMIT 10""",
    required=["year_from"], hops=3,
    scope="Ranking by summed race-result points (no sprint points), so it can differ from the official "
          "constructors' championship. Top 10 only."))

add(Template(
    "season_summary", "season_standings",
    "Size of a season: number of races, drivers, constructors and different winners.",
    """MATCH (s:Season {year: $year_from})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)
MATCH (r)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN s.year AS season, count(DISTINCT ra) AS races, count(DISTINCT d) AS drivers, count(DISTINCT c) AS constructors,
       count(DISTINCT CASE WHEN r.position = 1 THEN d END) AS different_winners""",
    required=["year_from"], hops=2,
    scope="Drivers = everyone with a race result that season, including one-off entries and non-starters."))

# ------------------------------------------------------------------ team history (the extra intent)
add(Template(
    "driver_teams", "team_history",
    "The constructors a driver drove for, with first and last season for each.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, c, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS entries
RETURN {DRIVER_NAME} AS driver, c.constructor_name AS constructor, first_season, last_season, entries
ORDER BY first_season ASC, last_season ASC LIMIT 25""",
    required=["driver_id"], optional=["year_from", "year_to"], hops=3,
    graph_cypher=f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, c, min(ra.date) AS first_date
MATCH (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {{date: first_date}})
MATCH (r)-[:FOR_CONSTRUCTOR]->(c)
MATCH p = (d)<-[:BY_DRIVER]-(r)-[:FOR_CONSTRUCTOR]->(c)
MATCH p2 = (r)-[:FOR_RACE]->(ra)
RETURN [p, p2] AS paths LIMIT 8""",
    scope="Based on race entries. The subgraph shows the driver's first race for each constructor."))

add(Template(
    "team_lineup", "team_history",
    "The drivers of one constructor in a season range.",
    f"""MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH c, d, count(r) AS entries, min(s.year) AS first_season, max(s.year) AS last_season
RETURN c.constructor_name AS constructor, {DRIVER_NAME} AS driver, entries, first_season, last_season
ORDER BY entries DESC, driver ASC LIMIT 15""",
    required=["constructor_id"], optional=["year_from", "year_to"], hops=3,
    graph_cypher=f"""MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS.format(s='s')}
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH c, d, max(ra.date) AS last_date
MATCH (c)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d)
MATCH (r)-[:FOR_RACE]->(ra:Race {{date: last_date}})
MATCH p = (c)<-[:FOR_CONSTRUCTOR]-(r)-[:BY_DRIVER]->(d)
MATCH p2 = (r)-[:FOR_RACE]->(ra)
RETURN [p, p2] AS paths LIMIT 6""",
    scope="Includes every driver with at least one race entry for the team in the period (reserves included). "
          "The subgraph shows each driver's last race for the team in the period."))

add(Template(
    "team_seasons", "team_history",
    "First and last season of one constructor in the data, with the number of seasons and races.",
    """MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WITH c, min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT s) AS seasons_raced, count(DISTINCT ra) AS races
OPTIONAL MATCH (v:Constructor)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(vr:Race)
WHERE v.constructor_name STARTS WITH c.constructor_name + '-'
WITH c, first_season, last_season, seasons_raced, races, v, min(vr.year) AS vf, max(vr.year) AS vl ORDER BY vf
RETURN c.constructor_name AS constructor, first_season, last_season, seasons_raced, races,
       collect(CASE WHEN v IS NOT NULL THEN v.constructor_name + ' (' + toString(vf) + '-' + toString(vl) + ')' END)
         AS listed_separately LIMIT 1""",
    required=["constructor_id"], hops=3,
    scope="first_season and last_season are the first and last season in which this constructor, under exactly this name, "
          "has a race entry in the data (1950-2024), and seasons_raced counts the seasons with an entry (fewer than the span "
          "if it missed years). A last season of 2024 means it was still racing at the end of the data. A renamed team is a "
          "different constructor with its own dates. listed_separately names other constructors whose name starts with this "
          "name and a hyphen (early cars with a different engine), each with its own years; they can be the same team or a "
          "different organisation, and are not included in the dates."))

add(Template(
    "team_changes", "team_history",
    "Drivers whose main constructor in one season differs from their main constructor in another season.",
    """MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.year IN [$year_from, $year_to]
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, ra.year AS yr, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, yr, collect(c)[0] AS main
WITH d, max(CASE WHEN yr = $year_from THEN main.constructor_name END) AS team_before,
     max(CASE WHEN yr = $year_to THEN main.constructor_name END) AS team_after
WHERE team_before IS NOT NULL AND team_after IS NOT NULL AND team_before <> team_after
RETURN d.forename + ' ' + d.surname AS driver, team_before, team_after
ORDER BY d.surname ASC LIMIT 25""",
    required=["year_from", "year_to"], hops=2,
    scope="Main team = the constructor with the most entries for the driver in that season (same rule as Milestone 2 "
          "query 5). Only drivers who raced in both seasons. A renamed team counts as a change (e.g. Racing Point -> Aston Martin)."))

# ------------------------------------------------------------------ facts for the prediction explanation
# Restricted to races strictly before the scored race ($before_date).
add(Template(
    "pre_driver_circuit", "podium_prediction",
    "Driver's record at the circuit before the scored race.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuit_id}})
WHERE ra.date < date($before_date)
WITH d, ci, count(DISTINCT ra) AS starts_here, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins_here,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums_here, toFloat(sum(r.positionOrder)) / count(r) AS avg_f,
     max(ra.date) AS latest
RETURN {DRIVER_NAME} AS driver, ci.circuit_name AS circuit, starts_here, wins_here, podiums_here,
       round(avg_f * 100) / 100 AS avg_finish_here, latest AS latest_race_date""",
    required=["driver_id", "circuit_id", "before_date"], hops=3,
    scope="Only races at this circuit strictly before the scored race."))

add(Template(
    "pre_constructor_form", "podium_prediction",
    "Constructor's podiums and reliability in the current and previous season, before the scored race.",
    f"""MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < date($before_date) AND ra.year >= $season - 1
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, count(r) AS entries, sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified, max(ra.date) AS latest
RETURN c.constructor_name AS constructor, entries, podiums,
       round(toFloat(classified) / entries * 1000) / 1000 AS reliability, latest AS latest_race_date""",
    required=["constructor_id", "before_date", "season"], hops=2,
    scope="Entries from the start of the previous season up to (not including) the scored race."))

add(Template(
    "pre_driver_season", "podium_prediction",
    "Driver's results earlier in the same season, before the scored race.",
    f"""MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.year = $season AND ra.date < date($before_date)
WITH d, count(ra) AS races_so_far, sum(r.points) AS points_so_far,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums_so_far,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins_so_far, max(ra.date) AS latest
RETURN {DRIVER_NAME} AS driver, races_so_far, points_so_far, podiums_so_far, wins_so_far, latest AS latest_race_date""",
    required=["driver_id", "season", "before_date"], hops=2,
    scope="Races of the same season strictly before the scored race."))

TEMPLATES = T


def all_params():
    return ["driver_id", "driver2_id", "constructor_id", "circuit_id", "race_id", "year_from", "year_to"]
