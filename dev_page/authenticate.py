
import hashlib

# User credentials (for demonstration purposes)
USER_CREDENTIALS = {
    "admin": "password123",  # username: password
    "user1": "ee12345",
    "john": "12345"
}

def hash_password(password):
    """Hash a password using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()

def authenticate(username, password):
    """Authenticate the user based on username and password."""
    if username in USER_CREDENTIALS:
        hashed_input_password = hash_password(password)
        hashed_stored_password = hash_password(USER_CREDENTIALS[username])
        return hashed_input_password == hashed_stored_password
    return False

