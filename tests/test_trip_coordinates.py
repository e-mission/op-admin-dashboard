import json
from unittest.mock import Mock, patch

import pandas as pd


def test_confirmed_trip_records_keep_numeric_coordinate_pairs(monkeypatch):
    with patch("emission.core.deployment_config.get_deployment_config", return_value={}):
        from utils import db_utils

    start, end = [-122.4, 37.7], [-122.3, 37.8]
    timeseries = Mock()
    timeseries.get_data_df.return_value = pd.DataFrame([{
        "start_loc": {"type": "Point", "coordinates": start},
        "end_loc": {"type": "Point", "coordinates": end},
        "distance": 1000,
        "duration": 60,
        "user_input": {"mode_confirm": "walking"},
    }])
    monkeypatch.setattr(db_utils.esta.TimeSeries, "get_aggregate_time_series", lambda: timeseries)
    monkeypatch.setattr(db_utils.esdsq, "store_dashboard_time", Mock())

    trips = db_utils.query_confirmed_trips("2026-01-01", "2026-01-02", "UTC")
    trip, = db_utils.df_to_filtered_records(trips)
    assert trip["start_coordinates"] == trip["data.start_loc.coordinates"] == start
    assert trip["end_coordinates"] == trip["data.end_loc.coordinates"] == end
    assert json.loads(trip["data.user_input"]) == {"mode_confirm": "walking"}
