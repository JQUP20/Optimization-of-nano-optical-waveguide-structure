"""
Evolutionary Optimization
========================

Genetic algorithm for waveguide structure optimization.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Callable
from dataclasses import dataclass
import sys
sys.path.append('..')
from waveguide.geometry import WaveguideParams


@dataclass
class EvolutionaryConfig:
    """Configuration for evolutionary optimization."""
    population_size: int = 50
    num_generations: int = 100
    mutation_rate: float = 0.1
    mutation_strength: float = 0.05
    crossover_rate: float = 0.7
    elite_fraction: float = 0.1
    tournament_size: int = 3

    # Parameter bounds
    param_bounds: Dict[str, Tuple[float, float]] = None

    def __post_init__(self):
        if self.param_bounds is None:
            self.param_bounds = {
                'width': (200, 800),  # nm
                'height': (200, 800),  # nm
                'length': (1, 10),  # μm
                'core_index': (2.8, 4.0),
                'cladding_index': (1.0, 1.8),
                'wavelength': (1200, 1800),  # nm
                'taper_angle': (0, 20),  # degrees
                'roughness': (0, 3)  # nm
            }


class Individual:
    """Represents an individual in the population."""

    def __init__(self, params: WaveguideParams, fitness: float = 0.0):
        self.params = params
        self.fitness = fitness
        self.objectives = {}  # Store multiple objectives

    def __lt__(self, other):
        return self.fitness < other.fitness

    def __repr__(self):
        return f"Individual(fitness={self.fitness:.4f})"


class EvolutionaryOptimizer:
    """Genetic algorithm optimizer for waveguide design.

    Uses evolutionary strategies to find optimal waveguide parameters
    by evolving a population over multiple generations.
    """

    def __init__(self, transmission_model,
                 mode_model=None,
                 config: Optional[EvolutionaryConfig] = None):
        """Initialize optimizer.

        Args:
            transmission_model: Trained TransmissionEfficiencyModel
            mode_model: Trained ModeDistributionModel (optional)
            config: Evolutionary optimization configuration
        """
        self.transmission_model = transmission_model
        self.mode_model = mode_model
        self.config = config or EvolutionaryConfig()

        self.transmission_model.eval()
        if self.mode_model is not None:
            self.mode_model.eval()

        self.population = []
        self.history = []

    def optimize(self, objective: str = 'maximize_transmission',
                 constraints: Optional[Dict[str, float]] = None,
                 initial_population: Optional[List[WaveguideParams]] = None) -> WaveguideParams:
        """Run evolutionary optimization.

        Args:
            objective: Optimization objective
            constraints: Constraint values
            initial_population: Optional starting population

        Returns:
            Best optimized parameters
        """
        print(f"Starting evolutionary optimization")
        print(f"Population size: {self.config.population_size}")
        print(f"Generations: {self.config.num_generations}")

        # Initialize population
        if initial_population is None:
            self.population = self._initialize_population()
        else:
            self.population = [Individual(p) for p in initial_population]
            # Fill remaining with random individuals
            while len(self.population) < self.config.population_size:
                params = self._generate_random_params()
                self.population.append(Individual(params))

        # Evaluate initial population
        self._evaluate_population(objective, constraints)

        # Evolution loop
        for generation in range(self.config.num_generations):
            # Select parents
            parents = self._selection()

            # Create offspring
            offspring = self._crossover_and_mutation(parents)

            # Evaluate offspring
            self._evaluate_individuals(offspring, objective, constraints)

            # Survivor selection (elitism + replacement)
            self.population = self._survivor_selection(offspring)

            # Track best individual
            best_individual = max(self.population, key=lambda x: x.fitness)

            # Log progress
            if generation % 10 == 0:
                avg_fitness = np.mean([ind.fitness for ind in self.population])
                print(f"Generation {generation}: "
                      f"Best fitness = {best_individual.fitness:.4f}, "
                      f"Avg fitness = {avg_fitness:.4f}")

                if 'transmission' in best_individual.objectives:
                    print(f"  Best transmission: {best_individual.objectives['transmission']:.4f}")

            # Store history
            self.history.append({
                'generation': generation,
                'best_fitness': best_individual.fitness,
                'avg_fitness': np.mean([ind.fitness for ind in self.population]),
                'best_params': best_individual.params,
                'best_objectives': best_individual.objectives.copy()
            })

        # Return best individual
        best_individual = max(self.population, key=lambda x: x.fitness)
        print(f"\nOptimization complete!")
        print(f"Best fitness: {best_individual.fitness:.4f}")
        print(f"Best parameters: {best_individual.params}")
        print(f"Objectives: {best_individual.objectives}")

        return best_individual.params

    def _initialize_population(self) -> List[Individual]:
        """Create initial random population."""
        population = []

        for _ in range(self.config.population_size):
            params = self._generate_random_params()
            population.append(Individual(params))

        return population

    def _generate_random_params(self) -> WaveguideParams:
        """Generate random waveguide parameters within bounds."""
        bounds = self.config.param_bounds

        return WaveguideParams(
            width=np.random.uniform(*bounds['width']),
            height=np.random.uniform(*bounds['height']),
            length=np.random.uniform(*bounds['length']),
            core_index=np.random.uniform(*bounds['core_index']),
            cladding_index=np.random.uniform(*bounds['cladding_index']),
            wavelength=np.random.uniform(*bounds['wavelength']),
            taper_angle=np.random.uniform(*bounds['taper_angle']),
            roughness=np.random.uniform(*bounds['roughness'])
        )

    def _evaluate_population(self, objective: str, constraints: Optional[Dict]):
        """Evaluate fitness for entire population."""
        self._evaluate_individuals(self.population, objective, constraints)

    def _evaluate_individuals(self, individuals: List[Individual],
                             objective: str, constraints: Optional[Dict]):
        """Evaluate fitness for a list of individuals."""
        # Batch evaluation for efficiency
        params_batch = np.array([ind.params.to_vector() for ind in individuals])

        # Get predictions from model
        import torch
        with torch.no_grad():
            inputs = torch.from_numpy(params_batch).float()
            predictions = self.transmission_model(inputs)

        # Calculate fitness for each individual
        for i, individual in enumerate(individuals):
            transmission = predictions['transmission'][i].item()
            loss_db_cm = predictions['loss_db_cm'][i].item()
            mode_eff_area = predictions['mode_eff_area'][i].item()
            mode_ellipticity = predictions['mode_ellipticity'][i].item()

            # Store objectives
            individual.objectives = {
                'transmission': transmission,
                'loss_db_cm': loss_db_cm,
                'mode_eff_area': mode_eff_area,
                'mode_ellipticity': mode_ellipticity
            }

            # Calculate fitness based on objective
            if objective == 'maximize_transmission':
                fitness = transmission
            elif objective == 'minimize_loss':
                fitness = 1.0 / (1.0 + loss_db_cm)
            elif objective == 'multi_objective':
                # Weighted sum of objectives
                fitness = 0.7 * transmission + 0.3 / (1.0 + loss_db_cm)
            else:
                fitness = transmission

            # Apply constraint penalties
            if constraints:
                if 'min_transmission' in constraints:
                    if transmission < constraints['min_transmission']:
                        fitness *= 0.5

                if 'max_loss_db_cm' in constraints:
                    if loss_db_cm > constraints['max_loss_db_cm']:
                        fitness *= 0.5

            individual.fitness = fitness

    def _selection(self) -> List[Individual]:
        """Select parents using tournament selection."""
        parents = []
        num_parents = self.config.population_size

        for _ in range(num_parents):
            # Tournament selection
            tournament = np.random.choice(
                self.population,
                size=self.config.tournament_size,
                replace=False
            )
            winner = max(tournament, key=lambda x: x.fitness)
            parents.append(winner)

        return parents

    def _crossover_and_mutation(self, parents: List[Individual]) -> List[Individual]:
        """Create offspring through crossover and mutation."""
        offspring = []

        for i in range(0, len(parents) - 1, 2):
            parent1 = parents[i]
            parent2 = parents[i + 1]

            # Crossover
            if np.random.random() < self.config.crossover_rate:
                child1_params, child2_params = self._crossover(
                    parent1.params, parent2.params
                )
            else:
                child1_params = parent1.params
                child2_params = parent2.params

            # Mutation
            child1_params = self._mutate(child1_params)
            child2_params = self._mutate(child2_params)

            offspring.append(Individual(child1_params))
            offspring.append(Individual(child2_params))

        return offspring

    def _crossover(self, params1: WaveguideParams,
                   params2: WaveguideParams) -> Tuple[WaveguideParams, WaveguideParams]:
        """Perform uniform crossover between two parameter sets."""
        vec1 = params1.to_vector()
        vec2 = params2.to_vector()

        # Uniform crossover
        mask = np.random.random(len(vec1)) < 0.5

        child1_vec = np.where(mask, vec1, vec2)
        child2_vec = np.where(mask, vec2, vec1)

        child1 = WaveguideParams.from_vector(child1_vec)
        child2 = WaveguideParams.from_vector(child2_vec)

        return child1, child2

    def _mutate(self, params: WaveguideParams) -> WaveguideParams:
        """Apply Gaussian mutation to parameters."""
        if np.random.random() > self.config.mutation_rate:
            return params

        vec = params.to_vector()

        # Gaussian mutation
        mutation = np.random.normal(0, self.config.mutation_strength, len(vec))
        mutated_vec = vec + mutation

        # Clip to valid range [0, 1] for normalized parameters
        mutated_vec = np.clip(mutated_vec, 0, 1)

        # Convert back to parameters
        mutated_params = WaveguideParams.from_vector(mutated_vec)

        # Validate
        if not mutated_params.validate():
            return params

        return mutated_params

    def _survivor_selection(self, offspring: List[Individual]) -> List[Individual]:
        """Select survivors using elitism."""
        # Combine population and offspring
        combined = self.population + offspring

        # Sort by fitness
        combined.sort(key=lambda x: x.fitness, reverse=True)

        # Keep top individuals (elitism)
        num_elite = int(self.config.elite_fraction * self.config.population_size)
        survivors = combined[:self.config.population_size]

        return survivors

    def get_pareto_front(self) -> List[Individual]:
        """Get Pareto-optimal individuals (for multi-objective optimization)."""
        pareto_front = []

        for individual in self.population:
            is_dominated = False

            for other in self.population:
                if individual is other:
                    continue

                # Check if individual is dominated by other
                if self._dominates(other, individual):
                    is_dominated = True
                    break

            if not is_dominated:
                pareto_front.append(individual)

        return pareto_front

    def _dominates(self, ind1: Individual, ind2: Individual) -> bool:
        """Check if ind1 dominates ind2 (for multi-objective)."""
        # ind1 dominates ind2 if it's better in at least one objective
        # and not worse in any objective

        transmission_better = (ind1.objectives['transmission'] >=
                             ind2.objectives['transmission'])
        loss_better = ind1.objectives['loss_db_cm'] <= ind2.objectives['loss_db_cm']

        # At least one strictly better
        transmission_strictly_better = (ind1.objectives['transmission'] >
                                       ind2.objectives['transmission'])
        loss_strictly_better = (ind1.objectives['loss_db_cm'] <
                              ind2.objectives['loss_db_cm'])

        return ((transmission_better and loss_better) and
                (transmission_strictly_better or loss_strictly_better))

    def get_optimization_history(self) -> List[Dict]:
        """Get optimization history."""
        return self.history
