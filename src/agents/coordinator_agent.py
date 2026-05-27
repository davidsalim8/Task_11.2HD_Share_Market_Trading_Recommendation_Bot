from src.agents.data_agent import DataAgent
from src.agents.analysis_agent import AnalysisAgent
from src.agents.ml_agent import MLAgent
from src.agents.explanation_agent import ExplanationAgent


class CoordinatorAgent:
    def __init__(self):
        self.data_agent = DataAgent()
        self.analysis_agent = AnalysisAgent()
        self.ml_agent = MLAgent()
        self.explanation_agent = ExplanationAgent()

    def stock_list(self):
        return self.data_agent.stock_list()

    def analyse(self, stock_code, question):
        stock_data = self.data_agent.get_data(stock_code)
        analysis = self.analysis_agent.analyse(stock_data)
        ml_result = self.ml_agent.predict(stock_data)
        final_action = self.final_decision(analysis, ml_result)
        explanation = self.explanation_agent.explain(stock_data, analysis, ml_result, final_action, question)

        return {
            "stock_data": stock_data,
            "analysis": analysis,
            "ml_result": ml_result,
            "final_action": final_action,
            "explanation": explanation,
        }

    def final_decision(self, analysis, ml_result):
        fund = analysis["fundamental"]["signal"]
        tech = analysis["technical"]["signal"]
        ml = ml_result["prediction"]

        if fund == "Positive" and tech == "Positive" and ml == "Buy":
            return "Buy"
        if fund == "Negative" and tech == "Negative":
            return "Sell"
        if ml == "Sell" and (fund == "Negative" or tech == "Negative"):
            return "Sell"
        return "Hold"
