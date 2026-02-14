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

#load pickle file
# Load the SVD model
with open(os.path.join(model_path, 'svd_model.pkl'), 'rb') as f:
    loaded_svd = pickle.load(f)

# Load the user similarity matrix
with open(os.path.join(model_path, 'user_similarity.pkl'), 'rb') as f:
    loaded_user_similarity = pickle.load(f)

# Load the user-item interaction matrix
with open(os.path.join(model_path, 'user_item_matrix.pkl'), 'rb') as f:
    loaded_user_item_matrix = pickle.load(f)

# Step 5: Create a function to get top-N recommendations for a specific user

def get_top_n_recommendations(user_id, n=5):
    user_index = loaded_user_item_matrix.index.get_loc(user_id)
    similarity_scores = loaded_user_similarity[user_index]
    similar_users_indices = similarity_scores.argsort()[::-1][1:]  # exclude the user itself

    # Get products from similar users
    similar_users = loaded_user_item_matrix.index[similar_users_indices][0:10]
    similar_users_products = loaded_user_item_matrix.loc[similar_users]

    # Sum the interactions of similar users
    product_scores = similar_users_products.sum(axis=0).sort_values(ascending=False)
    # print(product_scores)
    # Filter out products already purchased by the user
    user_products = loaded_user_item_matrix.loc[user_id]
    recommended_products = product_scores[~product_scores.index.isin(user_products[user_products > 0].index)]
    
    # Get the top-N recommended products
    # top_n_recommendations = recommended_products.head(n).index.tolist()
    # Get the top-N recommended products along with their scores
    top_n_recommendations = recommended_products.head(n)

     # Normalize the scores to get probabilities
    total_score = top_n_recommendations.sum()
    top_n_recommendations_probabilities = top_n_recommendations / total_score
    
    # Create a list of tuples containing product IDs and their probabilities
    top_n_recommendations_list = [(product_id, score) for product_id, score in top_n_recommendations_probabilities.items()]
    
    return top_n_recommendations_list


app = FastAPI()

#  API Router added to a Fast API
app.add_exception_handler(CustomException, my_exception_handler)

# # connection string of elastic 
# client = elastic_conn()

class Item(BaseModel):
    Customer_ID: int



@app.post("/cdp_next_purchase")
def ml_api(item : Item):
    try:
        Customer_ID = item.Customer_ID

        # Connect to MongoDB
        client = connect_to_mongodb(MONGO_URI)

        top_n_recommendations = get_top_n_recommendations(Customer_ID, n=10)

        similar_products_df = pd.DataFrame(top_n_recommendations, columns=['product_id', 'score'])

        # List of product IDs you want to match
        product_ids =  similar_products_df['product_id'].tolist()  # Update to your list of product IDs
        product_ids = [int(x) for x in product_ids]  # Convert values to int32

        product_master_data_columns = ['product_id','product_name','main_category','title']

        # Query to fetch data based on product IDs
        query = {"product_id": {"$in": product_ids}}

        cursor = fetch_data_from_collection(client,DB_NAME,product_master_collection,query,projection={column: True for column in product_master_data_columns})
        product_master_data = pd.DataFrame(list(cursor))
        product_master_data.drop("_id", axis=1, inplace=True)
        # Sort the product data based on the order of product IDs in recommendations
        product_master_data['product_id'] = product_master_data['product_id'].astype(int)
        product_master_data = pd.merge(product_master_data, similar_products_df, on='product_id', how='left')

        product_master_data = product_master_data.set_index('product_id').loc[product_ids].reset_index()
        product_recommendation =  product_master_data.to_json(orient='records')
        # Close MongoDB connection
        final_return = {}
        final_return['Customer_ID'] = Customer_ID
        final_return['next_purchase_reco'] = json.loads(product_recommendation)
        # final_return['product_recommendation'] =  product_ids
        # update_collection(client, DB_NAME, customer_master_collection,{"Customer_ID":int(Customer_ID)},{"$set": {"next_item_reco": product_ids}})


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
    uvicorn.run("main:app", host="0.0.0.0", port=3004)