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
