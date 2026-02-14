import requests
import json

def get_cdp_segmentation(customer_id):
    url = "http://localhost:3000/cdp_segmentation"

    payload = json.dumps({
      "Customer_ID": customer_id
    })
    headers = {
      'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)

    # Convert the response text to JSON
    segmentation_info = json.loads(response.text)

    return segmentation_info

# # Example usage:
# customer_id = 1008
# segmentation_info = get_cdp_segmentation(customer_id)
# print(segmentation_info)

def get_cdp_sentiment(customer_id):
    url = "http://localhost:3001/cdp_sentiment"

    payload = json.dumps({
      "Customer_ID": customer_id
    })
    headers = {
      'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)

    # Convert the response text to JSON
    sentiment_info = json.loads(response.text)

    return sentiment_info

# # Example usage:
# customer_id = 1008
# sentiment_info = get_cdp_sentiment(customer_id)
# print(sentiment_info)
