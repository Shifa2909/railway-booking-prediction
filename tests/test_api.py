import requests
import json
from typing import Dict, Any

def test_api(base_url: str = "http://localhost:5000") -> None:
    """Test the railway booking prediction API with various scenarios."""
    
    def make_prediction(data: Dict[str, Any]) -> Dict:
        """Helper function to make a prediction request."""
        response = requests.post(f"{base_url}/predict", json=data)
        return response.json() if response.ok else {"error": response.text, "status_code": response.status_code}

    # Test 1: Basic valid request
    print("\nTest 1: Valid booking request")
    valid_data = {
        "class_of_travel": "3AC",
        "quota": "GENERAL",
        "train_type": "Superfast",
        "booking_channel": "Web",
        "source_station": "DELHI",
        "destination_station": "MUMBAI",
        "travel_distance": 1400.0,
        "num_passengers": 2,
        "lead_time_days": 30,
        "wl_position_num": None,
        "seat_availability": 50,
        "number_of_stations": 15,
        "travel_time": 960
    }
    print(json.dumps(make_prediction(valid_data), indent=2))

    # Test 2: Invalid class of travel
    print("\nTest 2: Invalid class of travel")
    invalid_class_data = valid_data.copy()
    invalid_class_data["class_of_travel"] = "INVALID"
    print(json.dumps(make_prediction(invalid_class_data), indent=2))

    # Test 3: Same source and destination
    print("\nTest 3: Same source and destination")
    same_station_data = valid_data.copy()
    same_station_data["destination_station"] = "DELHI"
    print(json.dumps(make_prediction(same_station_data), indent=2))

    # Test 4: Invalid numeric values
    print("\nTest 4: Invalid numeric values")
    invalid_numeric_data = valid_data.copy()
    invalid_numeric_data["travel_distance"] = -100
    print(json.dumps(make_prediction(invalid_numeric_data), indent=2))

    # Test 5: Missing required field
    print("\nTest 5: Missing required field")
    missing_field_data = valid_data.copy()
    del missing_field_data["class_of_travel"]
    print(json.dumps(make_prediction(missing_field_data), indent=2))

if __name__ == "__main__":
    try:
        # First check if API is running
        health_check = requests.get("http://localhost:5000/")
        if health_check.ok:
            print("API is running. Starting tests...")
            test_api()
        else:
            print("Error: API is not responding")
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API. Make sure it's running on http://localhost:5000")