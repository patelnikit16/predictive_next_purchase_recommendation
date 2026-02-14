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


import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Concatenate
from tensorflow.keras.optimizers import Adam
import os
import pickle


# list of collection 
sales_collection = 'sales_order_data'
customer_service_collection = 'customer_service_data'
customer_master_collection =  'customer_master_data'
product_master_collection = 'product_master_data'
review_data_collection = 'review_data'

# Function to load the trained model
def load_model(model_path):
    return tf.keras.models.load_model(os.path.join(model_path, 'recommendation_model.h5'))


# Function to load the user-item interaction matrix
def load_user_item_matrix(model_path):
    with open(os.path.join(model_path, 'user_item_matrix1.pkl'), 'rb') as f:
        loaded_user_item_matrix = pickle.load(f)
    return loaded_user_item_matrix

# Load the trained model
loaded_model = load_model(model_path)

# Load the user-item interaction matrix
loaded_user_item_matrix = load_user_item_matrix(model_path)

# Prepare mappings
user_ids = np.array(loaded_user_item_matrix.index)
item_ids = np.array(loaded_user_item_matrix.columns)
user_to_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
index_to_user = {idx: user_id for user_id, idx in user_to_index.items()}

# Function to find top-N similar users
def find_similar_users(user_id, top_n=10):
    user_idx = user_to_index[user_id]
    user_vector = loaded_model.get_layer('user_embedding').get_weights()[0][user_idx]
    
    # Calculate cosine similarity between users
    all_user_vectors = loaded_model.get_layer('user_embedding').get_weights()[0]
    similarities = np.dot(all_user_vectors, user_vector) / (np.linalg.norm(all_user_vectors, axis=1) * np.linalg.norm(user_vector))
    
    # Get top-N similar users
    similar_user_indices = np.argsort(-similarities)[1:top_n+1]
    similar_user_ids = [index_to_user[idx] for idx in similar_user_indices]
    similar_user_scores = similarities[similar_user_indices]
    
    return similar_user_ids, similar_user_scores

# Function to recommend items for a given user based on similar users
def recommend_top_products(user_id, top_n_users=10, top_n_items=20):
    similar_user_ids, similar_user_scores = find_similar_users(user_id, top_n=top_n_users)
    similar_user_indices = [user_to_index[user_id] for user_id in similar_user_ids]
    
    # Aggregate items liked by similar users
    similar_users_items = loaded_user_item_matrix.values[similar_user_indices].sum(axis=0)
    
    # Remove items already liked by the target user
    user_idx = user_to_index[user_id]
    user_items = loaded_user_item_matrix.values[user_idx]
    recommended_items = similar_users_items - user_items
    
    # Calculate probabilities based on similarity scores
    total_score = sum(similar_user_scores)
    probabilities = [score / total_score for score in similar_user_scores]
    
    # Apply probabilities to recommended items
    recommended_items_indices = np.argsort(-recommended_items)[:top_n_items]
    recommended_product_ids = [item_ids[idx] for idx in recommended_items_indices]
    recommended_product_scores = [recommended_items[idx] * probabilities[i] for i, idx in enumerate(recommended_items_indices)]
    
    # Return recommendations in list format
    recommendations = [(recommended_product_ids[i], recommended_product_scores[i]) for i in range(top_n_items)]
    
    return recommendations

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
        top_n_items = 10
        top_n_recommendations = recommend_top_products(Customer_ID, top_n_users=top_n_items, top_n_items=top_n_items)
        
        similar_products_df = pd.DataFrame(top_n_recommendations, columns=['product_id', 'similar_products_reco'])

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
    uvicorn.run("main_deep:app", host="0.0.0.0", port=3004)