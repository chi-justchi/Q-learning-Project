# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp: mdp.MarkovDecisionProcess, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        """
          Run the value iteration algorithm. Note that in standard
          value iteration, V_k+1(...) depends on V_k(...)'s.
        """
        "*** YOUR CODE HERE ***"
        # the purpose of this function is to update the self.values dictionary with the values of each state
        # each states value is the maximum value of all possible actions in that state
        # the value of a state is the expected value of the reward and the discounted value of the next state
        # the value of the next state is the maximum value of all possible actions in that state
        for _ in range(self.iterations): # iterate over the number of iterations
            new_values = util.Counter() # create a new dictionary to store the updated values
            for state in self.mdp.getStates(): # iterate over all states
                # if the state is terminal, the value is 0
                if self.mdp.isTerminal(state):
                    new_values[state] = 0 # terminal state
                else: # if the state is not terminal
                    # get the value of each action in the state
                    action_values = []
                    for action in self.mdp.getPossibleActions(state): # iterate over all possible actions in the state
                        # compute the value of the action
                        action_values.append(self.computeQValueFromValues(state, action))
                    new_values[state] = max(action_values) # the value of the state is the maximum value of all possible actions in the state
            # update the values dictionary with the new values
            self.values = new_values

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        "*** YOUR CODE HERE ***"
        # the Q-value of an action in a state is the expected value of the reward and the discounted value of the next state
        q_value = 0 # initialize the Q-value
        for next_state, prob in self.mdp.getTransitionStatesAndProbs(state, action): # iterate over all possible next states
            # the reward is the reward of the action in the state
            reward = self.mdp.getReward(state, action, next_state)
            # the value of the next state is the value of the next state
            q_value += prob * (reward + self.discount * self.values[next_state]) # the equation means the expected value of the reward and the discounted value of the next state
        return q_value

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        "*** YOUR CODE HERE ***"
        # the policy is the best action in the given state according to the values currently stored in self.values
        if self.mdp.isTerminal(state):
            return None
        best_action = None
        max_value = float('-inf') # initialize the maximum value
        for action in self.mdp.getPossibleActions(state): # iterate over all possible actions in the state
            # the best action is the action with the maximum value
            q_value = self.computeQValueFromValues(state, action) # the Q-value of the action in the state
            if q_value > max_value: # this condition checks if the Q-value is greater than the maximum value
                max_value = q_value # if it is greater, update the maximum value
                best_action = action # then update the best action
        return best_action

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)
