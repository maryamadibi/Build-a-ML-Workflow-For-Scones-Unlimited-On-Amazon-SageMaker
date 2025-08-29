import json
import boto3
import base64
import os

s3 = boto3.client('s3')

def lambda_handler(event, context):
    """
    A function to serialize target data from S3.
    Expects event with keys: s3_bucket, s3_key.
    Returns body with base64 image_data and echoes s3 info + empty inferences list.
    """
    key = event.get("s3_key")
    bucket = event.get("s3_bucket")

    if not bucket or not key:
        raise ValueError("Missing s3_bucket or s3_key in the event")

    download_path = "/tmp/image.png"
    s3.download_file(bucket, key, download_path)

    with open(download_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    body = {
        "image_data": image_data,
        "s3_bucket": bucket,
        "s3_key": key,
        "inferences": []
    }

    return {
        "statusCode": 200,
        "body": body
    }

### second lambda function
#
#
#

import os
import io
import boto3
import json
import base64
# import sagemaker
# from sagemaker.serializers import IdentitySerializer


# setting the  environment variables
ENDPOINT_NAME = 'image-classification-2025-08-28-15-27-45-099'
# # We will be using the AWS's lightweight runtime solution to invoke an endpoint.
runtime= boto3.client('runtime.sagemaker')

def lambda_handler(event, context):

    # # Decode the image data
    image = base64.b64decode(event["body"]["image_data"])
    
    # Make a prediction:
    predictor = runtime.invoke_endpoint(EndpointName=ENDPOINT_NAME,
                                    #   ContentType='image/png',
                                    ContentType='application/x-image',
                                      Body=image)
    
    # We return the data back to the Step Function  
    event["inferences"] = json.loads(predictor['Body'].read().decode('utf-8'))  

    return {
        'statusCode': 200,
        'image_data': event['body']["image_data"],
        's3_bucket': event['body']["s3_bucket"],
        's3_key': event['body']["s3_key"],
        'inferences': event['inferences']  # must be a list
    }


### third lambda function
#
#
#

import json


THRESHOLD = 0.93

def lambda_handler(event, context):
    # Get the inferences from the event
    inferences = event.get('inferences')
    
    # Check if any values in any inferences are above THRESHOLD
    meets_threshold = (max(inferences) > THRESHOLD)
    
    # If our threshold is met, pass our data back out of the
    # Step Function, else, end the Step Function with an error
    if meets_threshold:
        pass
    else:
        raise ValueError("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }
