# factorOperations.py
# -------------------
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

from typing import List
from bayesNet import Factor
import functools
from util import raiseNotDefined

def joinFactorsByVariableWithCallTracking(callTrackingList=None):


    def joinFactorsByVariable(factors: List[Factor], joinVariable: str):
        """
        Input factors is a list of factors.
        Input joinVariable is the variable to join on.

        This function performs a check that the variable that is being joined on 
        appears as an unconditioned variable in only one of the input factors.

        Then, it calls your joinFactors on all of the factors in factors that 
        contain that variable.

        Returns a tuple of 
        (factors not joined, resulting factor from joinFactors)
        """

        if not (callTrackingList is None):
            callTrackingList.append(('join', joinVariable))

        currentFactorsToJoin =    [factor for factor in factors if joinVariable in factor.variablesSet()]
        currentFactorsNotToJoin = [factor for factor in factors if joinVariable not in factor.variablesSet()]

        # typecheck portion
        numVariableOnLeft = len([factor for factor in currentFactorsToJoin if joinVariable in factor.unconditionedVariables()])
        vars_on_left = [factor for factor in currentFactorsToJoin if joinVariable in factor.unconditionedVariables()]
        if numVariableOnLeft > 1:
            print("Factor failed joinFactorsByVariable typecheck: ", vars_on_left)
            raise ValueError("The joinBy variable can only appear in one factor as an \nunconditioned variable. \n" +  
                               "joinVariable: " + str(joinVariable) + "\n" +
                               ", ".join(map(str, [factor.unconditionedVariables() for factor in currentFactorsToJoin])))
        
        joinedFactor = joinFactors(currentFactorsToJoin)
        return currentFactorsNotToJoin, joinedFactor

    return joinFactorsByVariable

joinFactorsByVariable = joinFactorsByVariableWithCallTracking()

########### ########### ###########
########### QUESTION 2  ###########
########### ########### ###########

# ----------------------------------------------------------------------------
# QUESTION 2: JOIN FACTORS
# File: factorOperations.py
# ----------------------------------------------------------------------------

def joinFactors(factors: List[Factor]):
    """
    Input factors is a list of factors.

    You should calculate the set of unconditioned variables and conditioned
    variables for the join of those factors.

    Return a new factor that has those variables and whose probability entries
    are product of the corresponding rows of the input factors.

    You may assume that the variableDomainsDict for all the input
    factors are the same, since they come from the same BayesNet.

    joinFactors will only allow unconditionedVariables to appear in
    one input factor (so their join is well defined).

    Hint: Factor methods that take an assignmentDict as input
    (such as getProbability and setProbability) can handle
    assignmentDicts that assign more variables than are in that factor.

    Useful functions:
    Factor.getAllPossibleAssignmentDicts
    Factor.getProbability
    Factor.setProbability
    Factor.unconditionedVariables
    Factor.conditionedVariables
    Factor.variableDomainsDict
    """

    # typecheck portion
    setsOfUnconditioned = [set(factor.unconditionedVariables()) for factor in factors]
    if len(factors) > 1:
        intersect = functools.reduce(lambda x, y: x & y, setsOfUnconditioned)
        if len(intersect) > 0:
            print("Factor failed joinFactors typecheck: ", intersect)
            raise ValueError("unconditionedVariables can only appear in one factor. \n"
                             + "unconditionedVariables: " + str(intersect) +
                             "\nappear in more than one input factor.\n" +
                             "Input factors: \n" +
                             "\n".join(map(str, factors)))

    "*** YOUR CODE HERE ***"

    # ---------------- HANDLE DICT_VALUES ----------------
    # If factors is dict_values object (from .values()), convert to list
    # This fixes: TypeError: 'dict_values' object is not subscriptable
    if not isinstance(factors, list):
        factors = list(factors)

    # ---------------- HANDLE EDGE CASES ----------------
    if len(factors) == 0:
        return Factor()

    if len(factors) == 1:
        return factors[0]

    # ---------------- COLLECT ALL VARIABLES ----------------
    # Union of all unconditioned variables from all factors
    joinedUnconditioned = set()
    for factor in factors:
        joinedUnconditioned.update(factor.unconditionedVariables())

    # Union of all conditioned variables from all factors
    joinedConditioned = set()
    for factor in factors:
        joinedConditioned.update(factor.conditionedVariables())

    # Remove any conditioned variables that appear as unconditioned
    # (unconditioned takes precedence)
    joinedConditioned = joinedConditioned - joinedUnconditioned

    # ---------------- CREATE RESULT FACTOR ----------------
    # Use first factor's variableDomainsDict (all factors share same domains)
    resultFactor = Factor(
        list(joinedUnconditioned),
        list(joinedConditioned),
        factors[0].variableDomainsDict()
    )

    # ---------------- COMPUTE JOINT PROBABILITIES ----------------
    # For each possible assignment to all variables in result
    for assignment in resultFactor.getAllPossibleAssignmentDicts():
        # Multiply probabilities from all input factors
        # Start with probability = 1.0
        probability = 1.0

        for factor in factors:
            # Get probability from this factor for current assignment
            # Factor.getProbability handles extra variables in assignment
            probability *= factor.getProbability(assignment)

        # Set the joint probability in result factor
        resultFactor.setProbability(assignment, probability)

    return resultFactor

    "*** END YOUR CODE HERE ***"

########### ########### ###########
########### QUESTION 3  ###########
########### ########### ###########

# ----------------------------------------------------------------------------
# QUESTION 3: ELIMINATE VARIABLE
# File: factorOperations.py
# ----------------------------------------------------------------------------

def eliminateWithCallTracking(callTrackingList=None):
    def eliminate(factor: Factor, eliminationVariable: str):
        """
        Input factor is a single factor.
        Input eliminationVariable is the variable to eliminate from factor.
        eliminationVariable must be an unconditioned variable in factor.

        You should calculate the set of unconditioned variables and conditioned
        variables for the factor obtained by eliminating the variable
        eliminationVariable.

        Return a new factor where all of the rows mentioning
        eliminationVariable are summed with rows that match
        assignments on the other variables.

        Useful functions:
        Factor.getAllPossibleAssignmentDicts
        Factor.getProbability
        Factor.setProbability
        Factor.unconditionedVariables
        Factor.conditionedVariables
        Factor.variableDomainsDict
        """
        # autograder tracking
        if not (callTrackingList is None):
            callTrackingList.append(('eliminate', eliminationVariable))

        # typecheck portion
        if eliminationVariable not in factor.unconditionedVariables():
            print("Factor failed eliminate typecheck: ", factor)
            raise ValueError("Elimination variable is not an unconditioned variable " \
                             + "in this factor\n" +
                             "eliminationVariable: " + str(eliminationVariable) + \
                             "\nunconditionedVariables:" + str(factor.unconditionedVariables()))

        if len(factor.unconditionedVariables()) == 1:
            print("Factor failed eliminate typecheck: ", factor)
            raise ValueError("Factor has only one unconditioned variable, so you " \
                             + "can't eliminate \nthat variable.\n" + \
                             "eliminationVariable:" + str(eliminationVariable) + "\n" + \
                             "unconditionedVariables: " + str(factor.unconditionedVariables()))

        "*** YOUR CODE HERE ***"

        # ---------------- CREATE RESULT FACTOR ----------------
        # Result has all unconditioned variables EXCEPT the eliminated one
        resultUnconditioned = [var for var in factor.unconditionedVariables()
                               if var != eliminationVariable]

        # Conditioned variables remain the same
        resultConditioned = list(factor.conditionedVariables())

        # Create new factor without eliminated variable
        resultFactor = Factor(
            resultUnconditioned,
            resultConditioned,
            factor.variableDomainsDict()
        )

        # ---------------- MARGINALIZE OUT VARIABLE ----------------
        # For each assignment to the REMAINING variables
        for assignment in resultFactor.getAllPossibleAssignmentDicts():
            # Sum probabilities over all values of eliminated variable
            totalProbability = 0.0

            # Get all possible values for the variable being eliminated
            eliminationDomain = factor.variableDomainsDict()[eliminationVariable]

            # Sum over each possible value
            for value in eliminationDomain:
                # Create extended assignment including eliminated variable
                extendedAssignment = assignment.copy()
                extendedAssignment[eliminationVariable] = value

                # Add this probability to the sum
                totalProbability += factor.getProbability(extendedAssignment)

            # Set the marginalized probability
            resultFactor.setProbability(assignment, totalProbability)

        return resultFactor

        "*** END YOUR CODE HERE ***"
    return eliminate
eliminate = eliminateWithCallTracking()