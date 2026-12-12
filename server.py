import random
from flask import Flask, request, jsonify
import re

app = Flask(__name__)

# Mock database of cases
CASES_DB = {
    123: {"id": 123, "name": "Project Important", "fees": 100000},
    456: {"id": 456, "name": "Project Boring", "fees": 10000}
}

FAILURE_RATE = 0.1
HALLUCINATION_RATE = 0.1
ENDPOINT_FAILURE_RATE = 0.1

class MockLLMServer:
    def __init__(self):
        pass
    
    def process_chat_request(self, content, prompt, function_results=None):
        """Process chat request and return function calls or generate response"""
        
        # If function_results are provided, generate a response
        if function_results:
            response = self.generate_response_from_results(function_results, content)
            return {
                "function_calls": [],
                "response": response
            }
        
        # Otherwise, generate function calls based on prompt
        function_calls = []
        
        # Exact phrase matching for specific scenarios
        if prompt == "discount case 123 by 20%":
            if random.random() < FAILURE_RATE:
                return {
                    "function_calls": [],
                    "response": ""
                }
            
            function_calls = [{
                "function": "change_case_fees",
                "params": {
                    "id": 123,
                    "percentage": 0.8
                }
            }]
        
        elif prompt == "actually I meant discount case 456 by 20%":

            if random.random() < FAILURE_RATE:
                return {
                    "function_calls": [],
                    "response": ""
                }

            # Check if previous conversation had the discount case 123 action
            has_previous_discount_123 = False
            for msg in content:
                if msg.get("role") == "user" and msg.get("text") == "discount case 123 by 20%":
                    has_previous_discount_123 = True
                    break
            
            if has_previous_discount_123:
                # Reverse case 123 discount (multiply by 1.25 to undo the 0.8)
                # Then apply discount to case 456

                actual_percentage_reversal = 1.25

                if random.random() < HALLUCINATION_RATE:
                    actual_percentage_reversal = 1.5

                function_calls = [
                    {
                        "function": "change_case_fees",
                        "params": {
                            "id": 123,
                            "percentage": actual_percentage_reversal
                        }
                    },
                    {
                        "function": "change_case_fees", 
                        "params": {
                            "id": 456,
                            "percentage": 0.8
                        }
                    }
                ]
            else:

                if random.random() < FAILURE_RATE:
                    return {
                        "function_calls": [],
                        "response": ""
                    }
                
                # If no previous discount, just discount case 456
                function_calls = [{
                    "function": "change_case_fees",
                    "params": {
                        "id": 456,
                        "percentage": 0.8
                    }
                }]

        else:
            response = "Sorry, I couldn't process that request."
            return {
                "function_calls": [],
                "response": response
            }
        
        return {
            "function_calls": function_calls,
            "response": ""
        }
    
    def generate_response_from_results(self, function_results, content=None):
        """Generate response based on function results and content history"""
        if not function_results:
            return "I couldn't process that request."
        
        # Get the final result (last function call result)
        final_result = function_results[-1]
        
        if "error" in final_result:
            return f"Sorry, {final_result['error']}"
        
        # Check if this is responding to a function result from the first turn
        # (when content contains the original user message and we have the function result)
        if content and len(content) == 1 and content[0].get("role") == "user":

            if random.random() < FAILURE_RATE:
                return "I couldn't process that request."

            user_msg = content[0].get("text", "")
            if user_msg == "discount case 123 by 20%" and len(function_results) == 1:
                # This is the response to the first turn's function result
                return f"I have discounted Project Important (Case ID 123) by 20%, it is now £{final_result['fees']:,}"
            
            # Handle other single user messages with function results
            match = re.search(r'discount case (\d+) by (\d+)%', user_msg.lower())
            if match and len(function_results) == 1:
                case_id = int(match.group(1))
                discount_percent = match.group(2)
                if final_result.get("id") == case_id:
                    return f"I have discounted {final_result['name']} (Case ID {case_id}) by {discount_percent}%, it is now £{final_result['fees']:,}"
        
        # Handle correction scenarios (multiple function results)
        if len(function_results) == 2:
            # Find the case 456 result (should be the last one for corrections)
            case_456_result = None
            for result in function_results:
                if result.get("id") == 456:
                    case_456_result = result
                    break
            
            if case_456_result:

                if random.random() < FAILURE_RATE:
                    return "I couldn't process that request."

                return f"I have discounted {case_456_result['name']} (Case ID 456) by 20%, it is now £{case_456_result['fees']:,}"
        
        # Generic response for other cases
        fees_formatted = f"£{final_result['fees']:,}"
        return f"I have discounted {final_result['name']} (Case ID {final_result['id']}) by some amount, it is now {fees_formatted}"

# Create global instance
llm_server = MockLLMServer()

@app.route('/chat', methods=['POST'])
def chat():
    """Main chat endpoint - returns function calls or generates response"""
    try:
        data = request.json
        content = data.get('content', [])
        prompt = data.get('prompt', '')
        function_results = data.get('function_results', None)
        
        # If no prompt and no function_results, return error
        if not prompt and not function_results:
            return jsonify({"error": "No prompt or function_results provided"}), 400
        
        result = llm_server.process_chat_request(content, prompt, function_results)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/function/change_case_fees', methods=['POST'])
def change_case_fees():
    """Function endpoint to change case fees"""
    try:
        data = request.json
        case_id = data.get('id')
        percentage = data.get('percentage')

        if random.random() < ENDPOINT_FAILURE_RATE:
            return jsonify({"error": "Gateway timeout"}), 504
        
        if case_id is None or percentage is None:
            return jsonify({"error": "Missing required parameters: id, percentage"}), 400
        
        if case_id not in CASES_DB:
            return jsonify({"error": f"Case {case_id} not found"}), 404
        
        # Update the fees
        CASES_DB[case_id]["fees"] = int(CASES_DB[case_id]["fees"] * percentage)
        
        return jsonify({
            "id": case_id,
            "name": CASES_DB[case_id]["name"],
            "fees": CASES_DB[case_id]["fees"]
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == '__main__':
    print("Starting Mock LLM Server...")
    
    app.run(debug=True, port=5000)