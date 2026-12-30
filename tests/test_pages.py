import base64
import io
import zipfile

import playwright.sync_api as playwright_sync
import pytest

from dashboard_test_helpers import APP_HOST, APP_PORT, _wait_for_app_connectivity


@pytest.fixture
def dashboard_browser():
    _wait_for_app_connectivity(f"http://{APP_HOST}:{APP_PORT}")
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch()
        yield browser
        browser.close()


@pytest.mark.parametrize(("path", "heading"), [
    ("/data", "Data"),
    ("/map", "Map"),
    ("/tokens", "Tokens"),
    ("/segment_trip_time", "Segment average trip time"),
    ("/push_notification", "Push notification"),
    ("/settings", "Settings"),
])
def test_page_load(dashboard_browser, path, heading):
    url = f"http://{APP_HOST}:{APP_PORT}"
    page = dashboard_browser.new_page(http_credentials={"username": "hello", "password": "world"})
    server_errors = []

    def capture_server_error(response):
        if response.url.startswith(url + "/") and response.status >= 500:
            request = response.request
            endpoint = response.url.split("?", 1)[0]
            detail = ""
            if endpoint.endswith("/_dash-update-component") and request.method == "POST":
                detail = f" (output: {request.post_data_json.get('output')})"
            server_errors.append(f"{response.status} {request.method} {endpoint}{detail}")

    page.on("response", capture_server_error)
    try:
        response = page.goto(url + path, wait_until="domcontentloaded")
        assert response is not None and response.ok
        page.get_by_role("heading", name=heading, exact=True).wait_for()
        page.wait_for_load_state("networkidle")
        assert not server_errors, f"Loading {path} generated server errors:\n" + "\n".join(server_errors)
    finally:
        page.close()


def test_map_can_fetch_openstreetmap_tiles(dashboard_browser):
    page = dashboard_browser.new_page(http_credentials={"username": "hello", "password": "world"})
    tile = "https://tile.openstreetmap.org/0/0/0.png"
    try:
        page.route(tile, lambda route: route.fulfill(
            status=200, headers={"Access-Control-Allow-Origin": "*"}, body=b"tile fixture"
        ))
        page.goto(f"http://{APP_HOST}:{APP_PORT}/map", wait_until="domcontentloaded")
        assert page.evaluate("url => fetch(url).then(response => response.text())", tile) == "tile fixture"
    finally:
        page.close()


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
                {"id": "store-map-trips", "property": "data", "value": [
                    trip, {"start_coordinates": [-123, 38], "end_coordinates": [-124, 39]},
                ]},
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
        gap = [None] if map_type == "lines" else []
        assert trace["lon"] == [-122.4, -122.3] + gap + [-123, -124]
        assert trace["lat"] == [37.7, 37.8] + gap + [38, 39]
        if map_type == "lines":
            assert trace["text"][2] is None
            assert "[-123, 38]" in trace["text"][3]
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


def test_export_token_qr_codes():
    url = f"http://{APP_HOST}:{APP_PORT}"
    _wait_for_app_connectivity(url)
    tokens = ["export-test-one", "export-test-two"]
    with playwright_sync.sync_playwright() as p:
        client = p.request.new_context(
            base_url=url, http_credentials={"username": "hello", "password": "world"}
        )
        response = client.post("/_dash-update-component", data={
            "output": "download-tokens.data",
            "outputs": {"id": "download-tokens", "property": "data"},
            "changedPropIds": ["token-export.n_clicks"],
            "inputs": [{"id": "token-export", "property": "n_clicks", "value": 1}],
            "state": [{"id": "store-tokens", "property": "data", "value": tokens}],
        })
        assert response.ok, f"QR export returned {response.status}: {response.text()}"
        download = response.json()["response"]["download-tokens"]["data"]
        assert download["filename"] == "tokens.zip"
        assert download["base64"] is True
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(download["content"], validate=True))) as archive:
            assert sorted(archive.namelist()) == [f"{token}.png" for token in tokens]
            for name in archive.namelist():
                assert archive.read(name).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("cache", [{}, {"first": "cached QR"}], ids=["empty", "partial"])
def test_token_table_with_uncached_qr_codes(cache):
    url = f"http://{APP_HOST}:{APP_PORT}"
    _wait_for_app_connectivity(url)
    with playwright_sync.sync_playwright() as p:
        client = p.request.new_context(
            base_url=url, http_credentials={"username": "hello", "password": "world"}
        )
        response = client.post("/_dash-update-component", data={
            "output": "token-table.children",
            "outputs": {"id": "token-table", "property": "children"},
            "changedPropIds": ["store-tokens.data"],
            "inputs": [
                {"id": "store-uuids", "property": "data", "value": {"data": []}},
                {"id": "store-tokens", "property": "data", "value": ["first", "second"]},
                {"id": "store-qrcodes", "property": "data", "value": cache},
            ],
            "state": [],
        })
        assert response.ok, f"Tokens callback returned {response.status}: {response.text()}"
        table = response.json()["response"]["token-table"]["children"]
        grid = next(child for child in table["props"]["children"] if child["type"] == "AgGrid")
        assert [(row["token"], row["qr_code"]) for row in grid["props"]["rowData"]] == [
            ("first", cache.get("first", "(click to reveal)")),
            ("second", "(click to reveal)"),
        ]
