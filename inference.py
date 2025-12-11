# inference.py
# ------------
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


import random
import itertools
from ctypes import util
from typing import List, Dict, Tuple
import busters
import game
import bayesNet as bn
from bayesNet import normalize
import hunters
from util import manhattanDistance, raiseNotDefined
from factorOperations import joinFactorsByVariableWithCallTracking, joinFactors
from factorOperations import eliminateWithCallTracking

########### ########### ###########
########### QUESTION 1  ###########
########### ########### ###########

# ----------------------------------------------------------------------------
# QUESTION 1: CONSTRUCT BAYES NET
# File: inference.py
# ----------------------------------------------------------------------------

def constructBayesNet(gameState: hunters.GameState):
    """
    Construct an empty Bayes net according to the structure given in Figure 1
    of the project description.

    You *must* name all variables using the constants in this function.

    In this method, you should:
    - populate `variables` with the Bayes Net nodes
    - populate `edges` with every edge in the Bayes Net. we will represent each
      edge as a tuple `(from, to)`.
    - set each `variableDomainsDict[var] = values`, where `values` is a list
      of the possible assignments to `var`.
        - each agent position is a tuple (x, y) where x and y are 0-indexed
        - each observed distance is a noisy Manhattan distance:
          it's non-negative and |obs - true| <= MAX_NOISE
    - this uses slightly simplified mechanics vs the ones used later for simplicity
    """
    # ---------------- CONSTANTS ----------------
    PAC = "Pacman"
    GHOST0 = "Ghost0"
    GHOST1 = "Ghost1"
    OBS0 = "Observation0"
    OBS1 = "Observation1"
    X_RANGE = gameState.getWalls().width
    Y_RANGE = gameState.getWalls().height
    MAX_NOISE = 7

    variables = []
    edges = []
    variableDomainsDict = {}

    "*** YOUR CODE HERE ***"

    # ---------------- ADD VARIABLES ----------------
    variables.append(PAC)
    variables.append(GHOST0)
    variables.append(GHOST1)
    variables.append(OBS0)
    variables.append(OBS1)

    # ---------------- GET ALL GRID COORDINATES ----------------
    # CRITICAL: Include ALL (x,y) coordinates in the grid, including walls!
    # The Bayes Net structure needs the full domain, not just legal positions.
    # Wall constraints are handled later in factor operations.

    possiblePositions = []
    for x in range(X_RANGE):
        for y in range(Y_RANGE):
            possiblePositions.append((x, y))  # Include ALL coordinates

    # ---------------- SET POSITION DOMAINS ----------------
    # All three agents have the same domain: all grid coordinates
    variableDomainsDict[PAC] = possiblePositions
    variableDomainsDict[GHOST0] = possiblePositions
    variableDomainsDict[GHOST1] = possiblePositions

    # ---------------- SET OBSERVATION DOMAINS ----------------
    # Observations are non-negative integers
    # Maximum possible Manhattan distance in the grid
    maxManhattanDistance = (X_RANGE - 1) + (Y_RANGE - 1)

    # Observation can be true distance ± MAX_NOISE
    # So maximum observation is maxDistance + MAX_NOISE
    possibleObservations = list(range(maxManhattanDistance + MAX_NOISE + 1))

    variableDomainsDict[OBS0] = possibleObservations
    variableDomainsDict[OBS1] = possibleObservations

    # ---------------- ADD EDGES ----------------
    # Network structure (edges represent conditional dependencies):
    #   PAC      GHOST0     GHOST1
    #     \      /            |
    #      \    /             |
    #       OBS0            OBS1
    #
    # OBS0 depends on both Pacman and Ghost0 positions
    edges.append((PAC, OBS0))
    edges.append((GHOST0, OBS0))

    # OBS1 depends on both Pacman and Ghost1 positions
    edges.append((PAC, OBS1))
    edges.append((GHOST1, OBS1))

    "*** END YOUR CODE HERE ***"

    net = bn.constructEmptyBayesNet(variables, edges, variableDomainsDict)
    return net

def inferenceByEnumeration(bayesNet: bn, queryVariables: List[str], evidenceDict: Dict):
    """
    An inference by enumeration implementation provided as reference.
    This function performs a probabilistic inference query that
    returns the factor:

    P(queryVariables | evidenceDict)

    bayesNet:       The Bayes Net on which we are making a query.
    queryVariables: A list of the variables which are unconditioned in
                    the inference query.
    evidenceDict:   An assignment dict {variable : value} for the
                    variables which are presented as evidence
                    (conditioned) in the inference query. 
    """
    callTrackingList = []
    joinFactorsByVariable = joinFactorsByVariableWithCallTracking(callTrackingList)
    eliminate = eliminateWithCallTracking(callTrackingList)

    # initialize return variables and the variables to eliminate
    evidenceVariablesSet = set(evidenceDict.keys())
    queryVariablesSet = set(queryVariables)
    eliminationVariables = (bayesNet.variablesSet() - evidenceVariablesSet) - queryVariablesSet

    # grab all factors where we know the evidence variables (to reduce the size of the tables)
    currentFactorsList = bayesNet.getAllCPTsWithEvidence(evidenceDict)

    # join all factors by variable
    for joinVariable in bayesNet.variablesSet():
        currentFactorsList, joinedFactor = joinFactorsByVariable(currentFactorsList, joinVariable)
        currentFactorsList.append(joinedFactor)

    # currentFactorsList should contain the connected components of the graph now as factors, must join the connected components
    fullJoint = joinFactors(currentFactorsList)

    # marginalize all variables that aren't query or evidence
    incrementallyMarginalizedJoint = fullJoint
    for eliminationVariable in eliminationVariables:
        incrementallyMarginalizedJoint = eliminate(incrementallyMarginalizedJoint, eliminationVariable)

    fullJointOverQueryAndEvidence = incrementallyMarginalizedJoint

    # normalize so that the probability sums to one
    # the input factor contains only the query variables and the evidence variables, 
    # both as unconditioned variables
    queryConditionedOnEvidence = normalize(fullJointOverQueryAndEvidence)
    # now the factor is conditioned on the evidence variables

    # the order is join on all variables, then eliminate on all elimination variables
    return queryConditionedOnEvidence


# ============================================================================
# QUESTION 4: INFERENCE BY VARIABLE ELIMINATION
# File: inference.py (or factorOperations.py)
# ============================================================================

def inferenceByVariableEliminationWithCallTracking(callTrackingList=None):
    def inferenceByVariableElimination(bayesNet: bn, queryVariables: List[str],
                                       evidenceDict: Dict, eliminationOrder: List[str]):
        """
        This function performs probabilistic inference query that returns:

        P(queryVariables | evidenceDict)

        Algorithm:
        1. Get all CPTs with evidence
        2. For each variable in elimination order:
           - Join all factors containing that variable
           - Eliminate the variable from the joined factor
        3. Join all remaining factors
        4. Normalize the result

        Args:
            bayesNet: The Bayes Net on which we are making a query
            queryVariables: List of unconditioned variables in the query
            evidenceDict: Assignment dict {variable: value} for evidence
            eliminationOrder: Order to eliminate variables in

        Returns:
            Factor representing P(queryVariables | evidenceDict)
        """

        # Autograder tracking -- don't modify
        joinFactorsByVariable = joinFactorsByVariableWithCallTracking(callTrackingList)
        eliminate = eliminateWithCallTracking(callTrackingList)

        # Set elimination order if not provided
        if eliminationOrder is None:
            eliminationVariables = bayesNet.variablesSet() - set(queryVariables) - \
                                   set(evidenceDict.keys())
            eliminationOrder = sorted(list(eliminationVariables))

        "*** YOUR CODE HERE ***"

        # ---------------- STEP 1: GET ALL FACTORS ----------------
        # Get all CPTs (Conditional Probability Tables) with evidence applied
        # This returns factors specialized to the evidence values
        factors = bayesNet.getAllCPTsWithEvidence(evidenceDict)

        # ---------------- STEP 2: ELIMINATE VARIABLES ----------------
        # Process each variable in the elimination order
        for variable in eliminationOrder:
            # Join all factors that contain this variable
            # This combines all factors that mention the variable we're eliminating
            joinedFactor = joinFactorsByVariable(factors, variable)

            # Eliminate the variable from the joined factor
            # Special case: if only one unconditioned variable remains, skip elimination
            # (eliminating would give us a constant factor of 1, which isn't useful)
            if len(joinedFactor.unconditionedVariables()) > 1:
                eliminatedFactor = eliminate(joinedFactor, variable)
                # Add the eliminated factor back to our list
                factors.append(eliminatedFactor)

            # Remove all factors that contained the eliminated variable
            # (they've been replaced by eliminatedFactor)
            factors = [f for f in factors if variable not in f.variablesSet()]

        # ---------------- STEP 3: JOIN REMAINING FACTORS ----------------
        # After eliminating all variables, join remaining factors
        # These should only contain query variables and conditioned variables
        resultFactor = joinFactors(factors)

        # ---------------- STEP 4: NORMALIZE ----------------
        # Normalize so probabilities sum to 1
        # This gives us a proper conditional probability distribution
        resultFactor.normalize()

        return resultFactor

        "*** END YOUR CODE HERE ***"

    return inferenceByVariableElimination


inferenceByVariableElimination = inferenceByVariableEliminationWithCallTracking()

def sampleFromFactorRandomSource(randomSource=None):
    if randomSource is None:
        randomSource = random.Random()

    def sampleFromFactor(factor, conditionedAssignments=None):
        """
        Sample an assignment for unconditioned variables in factor with
        probability equal to the probability in the row of factor
        corresponding to that assignment.

        factor:                 The factor to sample from.
        conditionedAssignments: A dict of assignments for all conditioned
                                variables in the factor.  Can only be None
                                if there are no conditioned variables in
                                factor, otherwise must be nonzero.

        Useful for inferenceByLikelihoodWeightingSampling

        Returns an assignmentDict that contains the conditionedAssignments but 
        also a random assignment of the unconditioned variables given their 
        probability.
        """
        if conditionedAssignments is None and len(factor.conditionedVariables()) > 0:
            raise ValueError("Conditioned assignments must be provided since \n" +
                            "this factor has conditionedVariables: " + "\n" +
                            str(factor.conditionedVariables()))

        elif conditionedAssignments is not None:
            conditionedVariables = set([var for var in conditionedAssignments.keys()])

            if not conditionedVariables.issuperset(set(factor.conditionedVariables())):
                raise ValueError("Factor's conditioned variables need to be a subset of the \n"
                                    + "conditioned assignments passed in. \n" + \
                                "conditionedVariables: " + str(conditionedVariables) + "\n" +
                                "factor.conditionedVariables: " + str(set(factor.conditionedVariables())))

            # Reduce the domains of the variables that have been
            # conditioned upon for this factor 
            newVariableDomainsDict = factor.variableDomainsDict()
            for (var, assignment) in conditionedAssignments.items():
                newVariableDomainsDict[var] = [assignment]

            # Get the (hopefully) smaller conditional probability table
            # for this variable 
            CPT = factor.specializeVariableDomains(newVariableDomainsDict)
        else:
            CPT = factor
        
        # Get the probability of each row of the table (along with the
        # assignmentDict that it corresponds to)
        assignmentDicts = sorted([assignmentDict for assignmentDict in CPT.getAllPossibleAssignmentDicts()])
        assignmentDictProbabilities = [CPT.getProbability(assignmentDict) for assignmentDict in assignmentDicts]

        # calculate total probability in the factor and index each row by the 
        # cumulative sum of probability up to and including that row
        currentProbability = 0.0
        probabilityRange = []
        for i in range(len(assignmentDicts)):
            currentProbability += assignmentDictProbabilities[i]
            probabilityRange.append(currentProbability)

        totalProbability = probabilityRange[-1]

        # sample an assignment with probability equal to the probability in the row 
        # for that assignment in the factor
        pick = randomSource.uniform(0.0, totalProbability)
        for i in range(len(assignmentDicts)):
            if pick <= probabilityRange[i]:
                return assignmentDicts[i]

    return sampleFromFactor

sampleFromFactor = sampleFromFactorRandomSource()

class DiscreteDistribution(dict):
    """
    A DiscreteDistribution models belief distributions and weight distributions
    over a finite set of discrete keys.
    """
    def __getitem__(self, key):
        self.setdefault(key, 0)
        return dict.__getitem__(self, key)

    def copy(self):
        """
        Return a copy of the distribution.
        """
        return DiscreteDistribution(dict.copy(self))

    def argMax(self):
        """
        Return the key with the highest value.
        """
        if len(self.keys()) == 0:
            return None
        all = list(self.items())
        values = [x[1] for x in all]
        maxIndex = values.index(max(values))
        return all[maxIndex][0]

    def total(self):
        """
        Return the sum of values for all keys.
        """
        return float(sum(self.values()))
    
    ########### ########### ###########
    ########### QUESTION 5a ###########
    ########### ########### ###########

    def normalize(self):
        """
        Normalize the distribution such that the total value of all keys sums
        to 1. The ratio of values for all keys will remain the same. In the case
        where the total value of the distribution is 0, do nothing.

        >>> dist = DiscreteDistribution()
        >>> dist['a'] = 1
        >>> dist['b'] = 2
        >>> dist['c'] = 2
        >>> dist['d'] = 0
        >>> dist.normalize()
        >>> list(sorted(dist.items()))
        [('a', 0.2), ('b', 0.4), ('c', 0.4), ('d', 0.0)]
        >>> dist['e'] = 4
        >>> list(sorted(dist.items()))
        [('a', 0.2), ('b', 0.4), ('c', 0.4), ('d', 0.0), ('e', 4)]
        >>> empty = DiscreteDistribution()
        >>> empty.normalize()
        >>> empty
        {}
        """
        "*** YOUR CODE HERE ***"

        # ---------------- CALCULATE TOTAL ----------------
        # Sum all values in the distribution
        total = sum(self.values())

        # ---------------- HANDLE ZERO TOTAL ----------------
        # If total is 0, do nothing (avoid division by zero)
        if total == 0:
            return

        # ---------------- NORMALIZE ALL VALUES ----------------
        # Divide each value by the total so they sum to 1
        for key in self.keys():
            self[key] = self[key] / total

        "*** END YOUR CODE HERE ***"

    def sample(self):
        """
        Draw a random sample from the distribution and return the key, weighted
        by the values associated with each key.

        >>> dist = DiscreteDistribution()
        >>> dist['a'] = 1
        >>> dist['b'] = 2
        >>> dist['c'] = 2
        >>> dist['d'] = 0
        >>> N = 100000.0
        >>> samples = [dist.sample() for _ in range(int(N))]
        >>> round(samples.count('a') * 1.0/N, 1)  # proportion of 'a'
        0.2
        >>> round(samples.count('b') * 1.0/N, 1)
        0.4
        >>> round(samples.count('c') * 1.0/N, 1)
        0.4
        >>> round(samples.count('d') * 1.0/N, 1)
        0.0
        """
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"


class InferenceModule:
    """
    An inference module tracks a belief distribution over a ghost's location.
    """
    ############################################
    # Useful methods for all inference modules #
    ############################################

    def __init__(self, ghostAgent):
        """
        Set the ghost agent for later access.
        """
        self.ghostAgent = ghostAgent
        self.index = ghostAgent.index
        self.obs = []  # most recent observation position

    def getJailPosition(self):
        return (2 * self.ghostAgent.index - 1, 1)

    def getPositionDistributionHelper(self, gameState, pos, index, agent):
        try:
            jail = self.getJailPosition()
            gameState = self.setGhostPosition(gameState, pos, index + 1)
        except TypeError:
            jail = self.getJailPosition(index)
            gameState = self.setGhostPositions(gameState, pos)
        pacmanPosition = gameState.getPacmanPosition()
        ghostPosition = gameState.getGhostPosition(index + 1)  # The position you set
        dist = DiscreteDistribution()
        if pacmanPosition == ghostPosition:  # The ghost has been caught!
            dist[jail] = 1.0
            return dist
        pacmanSuccessorStates = game.Actions.getLegalNeighbors(pacmanPosition, \
                gameState.getWalls())  # Positions Pacman can move to
        if ghostPosition in pacmanSuccessorStates:  # Ghost could get caught
            mult = 1.0 / float(len(pacmanSuccessorStates))
            dist[jail] = mult
        else:
            mult = 0.0
        actionDist = agent.getDistribution(gameState)
        for action, prob in actionDist.items():
            successorPosition = game.Actions.getSuccessor(ghostPosition, action)
            if successorPosition in pacmanSuccessorStates:  # Ghost could get caught
                denom = float(len(actionDist))
                dist[jail] += prob * (1.0 / denom) * (1.0 - mult)
                dist[successorPosition] = prob * ((denom - 1.0) / denom) * (1.0 - mult)
            else:
                dist[successorPosition] = prob * (1.0 - mult)
        return dist

    def getPositionDistribution(self, gameState, pos, index=None, agent=None):
        """
        Return a distribution over successor positions of the ghost from the
        given gameState. You must first place the ghost in the gameState, using
        setGhostPosition below.
        """
        if index == None:
            index = self.index - 1
        if agent == None:
            agent = self.ghostAgent
        return self.getPositionDistributionHelper(gameState, pos, index, agent)
    
    ########### ########### ###########
    ########### QUESTION 5b ###########
    ########### ########### ###########

    def getObservationProb(self, noisyDistance: int, pacmanPosition: Tuple,
                           ghostPosition: Tuple, jailPosition: Tuple):
        """
        Return the probability P(noisyDistance | pacmanPosition, ghostPosition).

        The observation model gives us the probability of getting a particular
        noisy distance reading given the true positions of Pacman and the ghost.

        Args:
            noisyDistance: The observed noisy Manhattan distance
            pacmanPosition: Pacman's (x, y) position
            ghostPosition: Ghost's (x, y) position
            jailPosition: The jail position (where captured ghosts go)

        Returns:
            float: Probability of observing noisyDistance given the positions
        """
        "*** YOUR CODE HERE ***"

        # ---------------- SPECIAL CASE: GHOST IN JAIL ----------------
        # If ghost is in jail, we get no reading (None)
        # If noisyDistance is None and ghost is in jail: probability = 1.0
        # If noisyDistance is not None and ghost is in jail: probability = 0.0
        if ghostPosition == jailPosition:
            if noisyDistance is None:
                return 1.0
            else:
                return 0.0

        # ---------------- SPECIAL CASE: NO READING WHEN GHOST NOT IN JAIL ----------------
        # If we get no reading (None) but ghost is not in jail: probability = 0.0
        if noisyDistance is None:
            return 0.0

        # ---------------- CALCULATE TRUE DISTANCE ----------------
        # Calculate the actual Manhattan distance between Pacman and ghost
        trueDistance = util.manhattanDistance(pacmanPosition, ghostPosition)

        # ---------------- GET OBSERVATION PROBABILITY ----------------
        # Use the built-in observation distribution model
        # busters.getObservationDistribution gives P(observation | true distance)
        observationDistribution = busters.getObservationDistribution(noisyDistance)

        # Return the probability of this observation given the true distance
        return observationDistribution[trueDistance]

        "*** END YOUR CODE HERE ***"


    def setGhostPosition(self, gameState, ghostPosition, index):
        """
        Set the position of the ghost for this inference module to the specified
        position in the supplied gameState.

        Note that calling setGhostPosition does not change the position of the
        ghost in the GameState object used for tracking the true progression of
        the game.  The code in inference.py only ever receives a deep copy of
        the GameState object which is responsible for maintaining game state,
        not a reference to the original object.  Note also that the ghost
        distance observations are stored at the time the GameState object is
        created, so changing the position of the ghost will not affect the
        functioning of observe.
        """
        conf = game.Configuration(ghostPosition, game.Directions.STOP)
        gameState.data.agentStates[index] = game.AgentState(conf, False)
        return gameState

    def setGhostPositions(self, gameState, ghostPositions):
        """
        Sets the position of all ghosts to the values in ghostPositions.
        """
        for index, pos in enumerate(ghostPositions):
            conf = game.Configuration(pos, game.Directions.STOP)
            gameState.data.agentStates[index + 1] = game.AgentState(conf, False)
        return gameState

    def observe(self, gameState):
        """
        Collect the relevant noisy distance observation and pass it along.
        """
        distances = gameState.getNoisyGhostDistances()
        if len(distances) >= self.index:  # Check for missing observations
            obs = distances[self.index - 1]
            self.obs = obs
            self.observeUpdate(obs, gameState)

    def initialize(self, gameState):
        """
        Initialize beliefs to a uniform distribution over all legal positions.
        """
        self.legalPositions = [p for p in gameState.getWalls().asList(False) if p[1] > 1]
        self.allPositions = self.legalPositions + [self.getJailPosition()]
        self.initializeUniformly(gameState)

    ######################################
    # Methods that need to be overridden #
    ######################################

    def initializeUniformly(self, gameState):
        """
        Set the belief state to a uniform prior belief over all positions.
        """
        raise NotImplementedError

    def observeUpdate(self, observation, gameState):
        """
        Update beliefs based on the given distance observation and gameState.
        """
        raise NotImplementedError

    def elapseTime(self, gameState):
        """
        Predict beliefs for the next time step from a gameState.
        """
        raise NotImplementedError

    def getBeliefDistribution(self):
        """
        Return the agent's current belief state, a distribution over ghost
        locations conditioned on all evidence so far.
        """
        raise NotImplementedError


class ExactInference(InferenceModule):
    """
    The exact dynamic inference module should use forward algorithm updates to
    compute the exact belief function at each time step.
    """
    def initializeUniformly(self, gameState):
        """
        Begin with a uniform distribution over legal ghost positions (i.e., not
        including the jail position).
        """
        self.beliefs = DiscreteDistribution()
        for p in self.legalPositions:
            self.beliefs[p] = 1.0
        self.beliefs.normalize()
    
    ########### ########### ###########
    ########### QUESTION 6  ###########
    ########### ########### ###########

    # -----------------------------------------------------------------------------
    # QUESTION 6: OBSERVE UPDATE
    # File: inference.py (in ExactInference class)
    # -----------------------------------------------------------------------------

    def observeUpdate(self, observation: int, gameState: busters.GameState):
        """
        Update beliefs based on the distance observation and Pacman's position.

        The observation is the noisy Manhattan distance to the ghost you are
        tracking.

        self.allPositions is a list of the possible ghost positions, including
        the jail position. You should only consider positions that are in
        self.allPositions.

        The update model is not entirely stationary: it may depend on Pacman's
        current position. However, this is not a problem, as Pacman's current
        position is known.
        """
        "*** YOUR CODE HERE ***"

        # ---------------- GET OBSERVATION INFO ----------------
        # Get Pacman's current position
        pacmanPosition = gameState.getPacmanPosition()

        # Get the observation distribution (emission model)
        # This gives P(observation | true distance)
        observationDistribution = busters.getObservationDistribution(observation)

        # ---------------- SPECIAL CASE: GHOST CAPTURED ----------------
        # If observation is None, ghost has been eaten
        if observation is None:
            # Set all beliefs to 0
            self.beliefs.fill(0.0)
            # Place ghost in jail with probability 1.0
            self.beliefs[self.getJailPosition()] = 1.0
            return

        # ---------------- BAYESIAN UPDATE ----------------
        # Apply Bayes' Rule: P(position|observation) ∝ P(observation|position) × P(position)

        # For each possible ghost position
        for pos in self.allPositions:
            # Calculate true Manhattan distance from Pacman to this position
            trueDistance = util.manhattanDistance(pacmanPosition, pos)

            # Get P(observation | true distance) from emission model
            # This is the likelihood of getting this observation
            # given the ghost is at position pos
            emissionProbability = observationDistribution[trueDistance]

            # Apply Bayes' Rule:
            # posterior = likelihood × prior
            # P(pos|obs) ∝ P(obs|pos) × P(pos)
            self.beliefs[pos] = emissionProbability * self.beliefs[pos]

        "*** END YOUR CODE HERE ***"
        self.beliefs.normalize()

    ########### ########### ###########
    ########### QUESTION 7  ###########
    ########### ########### ###########

    # ============================================================================
    # QUESTION 7: ELAPSE TIME
    # File: inference.py (in ExactInference class)
    # ============================================================================

    def elapseTime(self, gameState: busters.GameState):
        """
        Predict beliefs in response to a time step passing from the current
        state.

        The transition model is not entirely stationary: it may depend on
        Pacman's current position. However, this is not a problem, as Pacman's
        current position is known.
        """
        "*** YOUR CODE HERE ***"

        # ---------------- PREDICTION STEP ----------------
        # Create new belief distribution for next time step
        newBeliefs = util.Counter()

        # For each possible NEW position the ghost could be at (time t+1)
        for newPos in self.allPositions:

            # Consider all possible OLD positions ghost could be at now (time t)
            for oldPos in self.allPositions:
                # Get transition model: P(newPos | oldPos, gameState)
                # This returns a distribution over possible next positions
                # given the ghost is currently at oldPos
                positionDistribution = self.getPositionDistribution(gameState, oldPos)

                # Apply Law of Total Probability:
                # P(newPos at t+1) = Σ P(newPos|oldPos) × P(oldPos at t)
                #
                # positionDistribution[newPos]: P(move from oldPos to newPos)
                # self.beliefs[oldPos]: P(ghost at oldPos now)
                newBeliefs[newPos] += positionDistribution[newPos] * self.beliefs[oldPos]

        # Update beliefs to predicted distribution
        self.beliefs = newBeliefs

        "*** END YOUR CODE HERE ***"

    def getBeliefDistribution(self):
        return self.beliefs


class ParticleFilter(InferenceModule):
    """
    A particle filter for approximately tracking a single ghost.
    """
    def __init__(self, ghostAgent, numParticles=300):
        InferenceModule.__init__(self, ghostAgent)
        self.setNumParticles(numParticles)

    def setNumParticles(self, numParticles):
        self.numParticles = numParticles
    
    ########### ########### ###########
    ########### QUESTION 9  ###########
    ########### ########### ###########

    def initializeUniformly(self, gameState: busters.GameState):
        """
        Initialize a list of particles. Use self.numParticles for the number of
        particles. Use self.legalPositions for the legal board positions where
        a particle could be located. Particles should be evenly (not randomly)
        distributed across positions in order to ensure a uniform prior. Use
        self.particles for the list of particles.
        """
        self.particles = []
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"

    def getBeliefDistribution(self):
        """
        Return the agent's current belief state, a distribution over ghost
        locations conditioned on all evidence and time passage. This method
        essentially converts a list of particles into a belief distribution.

        This function should return a normalized distribution.
        """
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"
    
    ########### ########### ###########
    ########### QUESTION 10 ###########
    ########### ########### ###########

    def observeUpdate(self, observation: int, gameState: busters.GameState):
        """
        Update beliefs based on the distance observation and Pacman's position.

        The observation is the noisy Manhattan distance to the ghost you are
        tracking.

        There is one special case that a correct implementation must handle.
        When all particles receive zero weight, the list of particles should
        be reinitialized by calling initializeUniformly. The total method of
        the DiscreteDistribution may be useful.
        """
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"
    
    ########### ########### ###########
    ########### QUESTION 11 ###########
    ########### ########### ###########

    def elapseTime(self, gameState):
        """
        Sample each particle's next state based on its current state and the
        gameState.
        """
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"



class JointParticleFilter(ParticleFilter):
    """
    JointParticleFilter tracks a joint distribution over tuples of all ghost
    positions.
    """
    def __init__(self, numParticles=600):
        self.setNumParticles(numParticles)

    def initialize(self, gameState, legalPositions):
        """
        Store information about the game, then initialize particles.
        """
        self.numGhosts = gameState.getNumAgents() - 1
        self.ghostAgents = []
        self.legalPositions = legalPositions
        self.initializeUniformly(gameState)

    ########### ########### ###########
    ########### QUESTION 12 ###########
    ########### ########### ###########

    def initializeUniformly(self, gameState):
        """
        Initialize particles to be consistent with a uniform prior. Particles
        should be evenly distributed across positions in order to ensure a
        uniform prior.
        """
        self.particles = []
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"

    def addGhostAgent(self, agent):
        """
        Each ghost agent is registered separately and stored (in case they are
        different).
        """
        self.ghostAgents.append(agent)

    def getJailPosition(self, i):
        return (2 * i + 1, 1)

    def observe(self, gameState):
        """
        Resample the set of particles using the likelihood of the noisy
        observations.
        """
        observation = gameState.getNoisyGhostDistances()
        self.observeUpdate(observation, gameState)

    ########### ########### ###########
    ########### QUESTION 13 ###########
    ########### ########### ###########

    def observeUpdate(self, observation, gameState):
        """
        Update beliefs based on the distance observation and Pacman's position.
        The observation is the noisy Manhattan distances to all ghosts you
        are tracking.
        There is one special case that a correct implementation must handle.
        When all particles receive zero weight, the list of particles should
        be reinitialized by calling initializeUniformly. The total method of
        the DiscreteDistribution may be useful.
        """
        "*** YOUR CODE HERE ***"
        raiseNotDefined()
        "*** END YOUR CODE HERE ***"

    ########### ########### ###########
    ########### QUESTION 14 ###########
    ########### ########### ###########

    def elapseTime(self, gameState):
        """
        Sample each particle's next state based on its current state and the
        gameState.
        """
        newParticles = []
        for oldParticle in self.particles:
            newParticle = list(oldParticle)  # A list of ghost positions

            # now loop through and update each entry in newParticle...
            "*** YOUR CODE HERE ***"
            raiseNotDefined()
            """*** END YOUR CODE HERE ***"""
            newParticles.append(tuple(newParticle))
        self.particles = newParticles


# One JointInference module is shared globally across instances of MarginalInference
jointInference = JointParticleFilter()


class MarginalInference(InferenceModule):
    """
    A wrapper around the JointInference module that returns marginal beliefs
    about ghosts.
    """
    def initializeUniformly(self, gameState):
        """
        Set the belief state to an initial, prior value.
        """
        if self.index == 1:
            jointInference.initialize(gameState, self.legalPositions)
        jointInference.addGhostAgent(self.ghostAgent)

    def observe(self, gameState):
        """
        Update beliefs based on the given distance observation and gameState.
        """
        if self.index == 1:
            jointInference.observe(gameState)

    def elapseTime(self, gameState):
        """
        Predict beliefs for a time step elapsing from a gameState.
        """
        if self.index == 1:
            jointInference.elapseTime(gameState)

    def getBeliefDistribution(self):
        """
        Return the marginal belief over a particular ghost by summing out the
        others.
        """
        jointDistribution = jointInference.getBeliefDistribution()
        dist = DiscreteDistribution()
        for t, prob in jointDistribution.items():
            dist[t[self.index - 1]] += prob
        return dist
