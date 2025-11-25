FROM data-service.inventec.com:1443/pytorch-transformer-gpu-emc:latest

# Set working directory (optional)
WORKDIR /app

COPY ../requirements.txt /app/requirements.txt

# Update pip and install or upgrade a package
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt 

# Optionally copy application code (if needed)
# COPY . .

CMD ["bash"]
