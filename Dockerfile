# Use an official Python lightweight image
FROM python:3.12-slim

# Set the working directory in the container
WORKDIR /app

# Copy the dependencies file and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code and the serialized model
# Assuming the root directory contains src/ and models/
COPY src/ /app/src/
COPY models/ /app/models/

# Expose the port required by Hugging Face Spaces
EXPOSE 7860

# Command to run the FastAPI application
# Host is set to 0.0.0.0 to allow external access, port is 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]