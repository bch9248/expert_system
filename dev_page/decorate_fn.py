
def not_used(func):
    def wrapper(*args, **kwargs):
        print(f"Warning: Function '{func.__name__}' is marked as not used.")
        return func(*args, **kwargs)
    return wrapper
