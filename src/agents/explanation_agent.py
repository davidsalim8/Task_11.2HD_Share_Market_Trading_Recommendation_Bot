try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

AZURE_OPENAI_ENDPOINT = "https://share-trading-bot2.services.ai.azure.com/api/projects/Share-Trading-Bot/openai/v1/"
AZURE_OPENAI_API_KEY = "PASTE_KEY_HERE"
AZURE_OPENAI_DEPLOYMENT = "gpt-4o-mini"


class ExplanationAgent:
    def explain(self, stock_data, analysis, ml_result, final_action, question):
        use_azure = (
            OpenAI is not None
            and AZURE_OPENAI_ENDPOINT
            and AZURE_OPENAI_API_KEY
            and AZURE_OPENAI_DEPLOYMENT
            and "PASTE_" not in AZURE_OPENAI_API_KEY
        )
        if use_azure:
            answer = self.azure_explanation(stock_data, analysis, ml_result, final_action, question)
            if answer:
                return answer
        
        return self.simple_explanation(stock_data, analysis, ml_result, final_action)

    def azure_explanation(self, stock_data, analysis, ml_result, final_action, question):
        try:
            f = stock_data["fundamentals"]
            l = stock_data["latest"]

            client = OpenAI(
                base_url=AZURE_OPENAI_ENDPOINT,
                api_key=AZURE_OPENAI_API_KEY,
            )

            prompt = f"""
Question: {question}
Company: {f['company_name']} ({f['stock_code']})
Final recommendation: {final_action}
ML prediction: {ml_result['prediction']}
Fundamental signal: {analysis['fundamental']['signal']}; reasons: {analysis['fundamental']['reasons']}
Technical signal: {analysis['technical']['signal']}; reasons: {analysis['technical']['reasons']}
Current price: AUD {l['close']:.2f}; 
MA20: AUD {l['ma20']:.2f}; 
MA50: AUD {l['ma50']:.2f}; 
RSI: {l['rsi14']:.1f}
Stop loss: AUD {analysis['risk']['stop_loss']:.2f}; 
Risk level: {analysis['risk']['risk_level']}

Write a short explanation in 3 short paragraphs only:
1. Explain the final recommendation.
2. Explain the fundamental and technical signals.
3. Where current price is and explain the stop loss and risk level.

Do not use a long numbered list.

"""
            response = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": "You are a cautious educational share analysis assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=450,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Azure OpenAI was not used: {e}")
            return ""

    def simple_explanation(self, stock_data, analysis, ml_result, final_action):
        f = stock_data["fundamentals"]
        l = stock_data["latest"]
        
        return f"""
### Recommendation: {final_action}

For **{f['company_name']} ({f['stock_code']})**, the bot recommends **{final_action}**.

The fundamental signal is **{analysis['fundamental']['signal']}** because {' '.join(analysis['fundamental']['reasons'])}

The technical signal is **{analysis['technical']['signal']}**. {' '.join(analysis['technical']['reasons'])}

Current price is **AUD {l['close']:.2f}**, MA20 is **AUD {l['ma20']:.2f}**, MA50 is **AUD {l['ma50']:.2f}**, and RSI is **{l['rsi14']:.1f}**. 

Suggested stop loss is **AUD {analysis['risk']['stop_loss']:.2f}**. Risk level is **{analysis['risk']['risk_level']}**.

"""
