# AI Customer Support Triage System

An intelligent agent system built with the `openai-agents` SDK that automatically triages and responds to customer support tickets.

## About The Project

This project demonstrates a multi-agent workflow where an orchestrator agent delegates tasks to specialized AI agents for billing, technical support, and response polishing. It's designed to automate first-line customer support, improving response times and efficiency.

## Features

- **Triage Agent**: Analyzes incoming tickets and routes them.
- **Billing Specialist**: Handles financial queries.
- **Technical Troubleshooter**: Solves technical issues.
- **Tone Polisher**: Ensures all responses are professional and empathetic.

## Getting Started

Follow these steps to get a local copy up and running.

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Installation

1.  Clone the repo
    ```sh
    git clone [https://github.com/your_username/your_repository.git](https://github.com/your_username/your_repository.git)
    ```
2.  Create and activate a virtual environment
    ```sh
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```
3.  Install dependencies
    ```sh
    pip install -r requirements.txt
    ```
4.  Set up your environment variables
    - Create a `.env` file in the root directory.
    - Add your OpenAI API key to it:
      ```env
      OPENAI_API_KEY="sk-..."
      ```

## Usage

To run the agent system, execute the main script:

```sh
python project_name/main.py
```

You can change the `customer_request` variable in the script to test different scenarios.

## License

Distributed under the MIT License. See `LICENSE.txt` for more information.
