import playwright.sync_api as playwright_sync
import pytest

from dashboard_test_helpers import APP_HOST, APP_PORT, _wait_for_app_connectivity


@pytest.mark.parametrize(("map_type", "trace_type"), [
    ("heatmap", "densitymap"),
    ("bubble", "scattermap"),
    ("lines", "scattermap"),
])
def test_trip_map_callback_with_data(map_type, trace_type):
    url = f"http://{APP_HOST}:{APP_PORT}"
    _wait_for_app_connectivity(url)
    trip = {
        "start_coordinates": [-122.4, 37.7],
        "end_coordinates": [-122.3, 37.8],
        "mode_confirm_color": "blue",
    }
    with playwright_sync.sync_playwright() as p:
        client = p.request.new_context(
            base_url=url, http_credentials={"username": "hello", "password": "world"}
        )
        response = client.post("/_dash-update-component", data={
            "output": "trip-map-row.children",
            "outputs": {"id": "trip-map-row", "property": "children"},
            "changedPropIds": ["store-map-trips.data"],
            "inputs": [
                {"id": "store-map-trips", "property": "data", "value": [trip]},
                {"id": "map-type-dropdown", "property": "value", "value": map_type},
                [], [],  # No matching filter dropdown values or IDs
            ],
            "state": [],
        })
        assert response.ok, f"Map callback returned {response.status}: {response.text()}"
        row = response.json()["response"]["trip-map-row"]["children"]
        figure = next(child["props"]["figure"] for child in row["props"]["children"]
                      if child["type"] == "Graph")
        trace, = figure["data"]
        assert trace["type"] == trace_type
        assert trace["lon"] == [-122.4, -122.3]
        assert trace["lat"] == [37.7, 37.8]
        assert figure["layout"]["map"]["style"] == "open-street-map"


def test_users_table_with_incomplete_profiles():
    url = f"http://{APP_HOST}:{APP_PORT}"
    _wait_for_app_connectivity(url)
    users = [
        {"user_id": "one", "user_token": "first", "total_trips": 4, "labeled_trips": 2,
         "manufacturer": "Example", "last_sync_ts": 86400},
        {"user_id": "two", "user_token": "second"},
    ]
    inputs = [
        ("tabs-datatable", "value", "tab-users-datatable"),
        ("store-uuids", "data", {"data": users}),
        ("store-excluded-uuids", "data", {"data": []}),
        ("store-trips", "data", {}),
        ("store-surveys", "data", {}),
        ("store-trajectories", "data", {}),
        ("date-picker", "start_date", "2026-01-01"),
        ("date-picker", "end_date", "2026-01-02"),
        ("date-picker-timezone", "value", "UTC"),
        ("keylist-switch", "value", "analysis/recreated_location"),
    ]
    with playwright_sync.sync_playwright() as p:
        client = p.request.new_context(
            base_url=url, http_credentials={"username": "hello", "password": "world"}
        )
        response = client.post("/_dash-update-component", data={
            "output": "tabs-content.children",
            "outputs": {"id": "tabs-content", "property": "children"},
            "changedPropIds": ["store-uuids.data"],
            "inputs": [{"id": i, "property": prop, "value": v} for i, prop, v in inputs],
            "state": [],
        })
        assert response.ok, f"Users callback returned {response.status}: {response.text()}"
        content = response.json()["response"]["tabs-content"]["children"]
        table = content["props"]["children"][0]
        grid = next(child for child in table["props"]["children"] if child["type"] == "AgGrid")
        complete, incomplete = grid["props"]["rowData"]
        assert grid["props"]["id"]["id"] == "uuids"
        assert complete["manufacturer"] == "Example"
        assert complete["last_sync_ts"] == "1970-01-02 00:00:00"
        assert incomplete["manufacturer"] == "N/A"
        assert incomplete["last_sync_ts"] == "N/A"
        assert complete["total_trips"] == 4
        assert complete["labeled_trips_pct"] == "50.0%"
        assert incomplete["total_trips"] == "N/A"
        assert incomplete["labeled_trips_pct"] == "N/A"
