from script.variable import *
from script.create_files import *
from script.exception_handling import CustomException,my_exception_handler
from script.mongo_db import *
from script.function import *

import pandas as pd
import numpy as np
import json

# api serving packages
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel



# list of collection 
sales_collection = 'sales_order_data'
customer_service_collection = 'customer_service_data'
customer_master_collection =  'customer_master_data'
product_master_collection = 'product_master_data'
review_data_collection = 'review_data'

# Load the user-item interaction matrix
with open(os.path.join(model_path, 'user_item_matrix.pkl'), 'rb') as f:
    loaded_user_item_matrix = pickle.load(f)


def cosine_similarity(user_item_matrix, user_id):
    # Normalize the user-item matrix
    normalized_matrix = user_item_matrix.div(np.linalg.norm(user_item_matrix, axis=1), axis=0)
    
    # Get the user vector
    user_vector = normalized_matrix.loc[user_id].values.reshape(1, -1)
    
    # Compute cosine similarity between the user vector and all other users
    similarity_scores = np.dot(normalized_matrix.values, user_vector.T).flatten()
    
    return similarity_scores

def user_based_cf(user_item_matrix, user_id, n=5):
    # Calculate cosine similarity between the given user and all other users
    similarity_scores = cosine_similarity(user_item_matrix, user_id)

    # Sort users by similarity in descending order and exclude the user itself
    similar_users_indices = similarity_scores.argsort()[::-1][1:]

    # Get top-N similar users
    similar_users = user_item_matrix.index[similar_users_indices][0:10]

    # Get items that the user hasn't interacted with
    user_items = user_item_matrix.loc[user_id]
    unrated_items = user_items[user_items == 0].index

    # Calculate recommendation scores based on similar users' interactions
    recommendation_scores = user_item_matrix.loc[similar_users, unrated_items].sum()

    # Get top-N recommended items
    top_n_recommendations = recommendation_scores.sort_values(ascending=False).head(n)
    return top_n_recommendations

app = FastAPI()

#  API Router added to a Fast API
app.add_exception_handler(CustomException, my_exception_handler)

# # connection string of elastic 
# client = elastic_conn()

class Item(BaseModel):
    Customer_ID: int



@app.post("/cdp_recommendation")
def ml_api(item : Item):
    try:
        Customer_ID = item.Customer_ID

        # Connect to MongoDB
        client = connect_to_mongodb(MONGO_URI)

        top_n_recommendations = user_based_cf(loaded_user_item_matrix, Customer_ID, n=20)
        # List of product IDs you want to match
        product_ids = top_n_recommendations # Update to your list of product IDs
        product_ids = [int(x) for x in product_ids]  # Convert values to int32

        # product_master_data_columns = ['product_id', 'main_category','title']

        # # Query to fetch data based on product IDs
        # query = {"product_id": {"$in": product_ids}}

        # cursor = fetch_data_from_collection(client,DB_NAME,product_master_collection,query,projection={column: True for column in product_master_data_columns})
        # product_master_data = pd.DataFrame(list(cursor))
        # product_master_data.drop("_id", axis=1, inplace=True)
        # # Sort the product data based on the order of product IDs in recommendations
        # product_master_data['product_id'] = product_master_data['product_id'].astype(int)
        # product_master_data = product_master_data.set_index('product_id').loc[product_ids].reset_index()

        # product_recommendation =  product_master_data.to_json(orient='records')
        # Close MongoDB connection
        final_return = {}
        final_return['Customer_ID'] = Customer_ID
        # final_return['product_recommendation'] = json.loads(product_recommendation)
        final_return['product_recommendation'] =  product_ids

        client.close()
        return final_return


    except Exception as error:
        # Close MongoDB connection
    
        error_type, message, traceback = sys.exc_info()
        raise CustomException(404,error_type.__name__, message, 
                          traceback.tb_frame.f_code.co_filename,
                          traceback.tb_frame.f_code.co_name,
                          traceback.tb_lineno)


        
if __name__ == "__main__":
    uvicorn.run("main_colab:app", host="0.0.0.0", port=3003)