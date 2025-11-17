import click
import requests

API_URL = "http://localhost:8000/predict"

@click.group()
def cli():
    """Email Spam Classifier CLI"""
    pass

@cli.command()
@click.argument("message")
def classify(message):
    """Classify a message as spam or ham via API"""
    try:
        response = requests.post(API_URL, json={"text": message})
        if response.status_code == 200:
            label = response.json()["label"]
            click.echo(f"Result: {label}")
        else:
            click.echo(f"Error: {response.status_code}")
    except requests.exceptions.ConnectionError:
        click.echo("❌ Cannot connect to API. Make sure FastAPI is running.")

if __name__ == "__main__":
    cli()
