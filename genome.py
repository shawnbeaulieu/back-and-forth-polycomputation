from simulate import assembly
import constants as c
import random
import math
import numpy as np
import sys
import os
import pickle
import uuid
import itertools

# genome is an array of real numbers between [1, 10]
# need to change the dimension of the grid on line 17

class GENOME:

    def __init__(self, num_fitnesses, id):
        self.ID = id #self.set_uuid()
        self.age = 0
        # total number of the particles in 5 by 6 grid
        self.n_col = 5
        self.n_row = 4
        self.N = self.n_col*self.n_row

        in_nodes = 21
        hidden_nodes = 64
        int_nodes = 32
        out_nodes = 1

        self.nudge_controller = {}#{'w': {}, 'b':{}}
        #self.nudge_controller['w'][0] = np.random.normal(0, 0.05, (in_nodes, hidden_nodes))
        #self.nudge_controller['w'][1] = np.random.normal(0, 0.05, (hidden_nodes, hidden_nodes))
        #self.nudge_controller['w'][2] = np.random.normal(0, 0.05, (hidden_nodes, out_nodes))

        #self.nudge_controller['b'][1] = np.zeros(hidden_nodes)
        #self.nudge_controller['b'][2] = np.zeros(out_nodes)

        #self.nudge_controller['times'] = np.ones(hidden_nodes)
        #self.nudge_controller['gains'] = np.ones(hidden_nodes)

        self.update_controller = {'w': {}, 'b':{}}

        sigma = np.sqrt(2 / in_nodes) * 2.5
        limit_int = np.sqrt(2. / hidden_nodes)
        limit_out = np.sqrt(6. / (out_nodes + int_nodes))

        self.update_controller['w'][0] = np.random.normal(0, sigma, (in_nodes, hidden_nodes))

        self.update_controller['w'][1] = np.random.randn(hidden_nodes, hidden_nodes)
        self.update_controller['w'][1] /= np.sqrt(hidden_nodes)
        self.update_controller['w'][1] *= 0.9
        self.update_controller['w'][2] = np.random.uniform(-limit_int, limit_int, (hidden_nodes, int_nodes))
        self.update_controller['w'][3] = np.random.uniform(-limit_out, limit_out, (int_nodes, out_nodes))

        self.update_controller['b'][1] = np.zeros(hidden_nodes)
        self.update_controller['b'][2] = np.zeros(int_nodes)
        self.update_controller['b'][3] = np.zeros(out_nodes)

        locations = np.random.choice(range(self.N), 4, replace=False)

        self.out_loc = locations[0]
        self.s_loc = locations[1]
        self.in1_loc = locations[2]
        self.in2_loc = locations[3]

        not_options = [self.in1_loc, self.in2_loc, self.s_loc, self.out_loc]
        options = [l for l in range(self.N) if l not in not_options]
        self.e_loc = np.random.choice(options, 2, replace=False)

        self.needs_eval = True
        self.fitnesses = [0.0 for x in range(num_fitnesses)]

        # determines if this individual was already evaluated
        self.needs_eval = True
        self.results = []
        self.stiffies = []

    def aging(self):
        self.age = self.age + 1

    def dominates(self, other):
        # returns True if self dominates other param other, False otherwise.

        self_min_traits = self.get_minimize_vals()
        self_max_traits = self.get_maximize_vals()

        other_min_traits = other.get_minimize_vals()
        other_max_traits = other.get_maximize_vals()

        # all min traits must be at least as small as corresponding min traits
        if list(filter(lambda x: x[0] > x[1], zip(self_min_traits, other_min_traits))):
            return False

        # all max traits must be at least as large as corresponding max traits
        if list(filter(lambda x: x[0] < x[1], zip(self_max_traits, other_max_traits))):
            return False

        # any min trait smaller than other min trait
        if list(filter(lambda x: x[0] < x[1], zip(self_min_traits, other_min_traits))):
            return True

        # any max trait larger than other max trait
        if list(filter(lambda x: x[0] > x[1], zip(self_max_traits, other_max_traits))):
            return True

        # all fitness values are the same, default to return False.
        return self.ID < other.ID

    def distance(self, other):
        # checks the distance in genotype space, if they are close enough, returns true

        nudge_dist = np.abs(self.nudge_controller['w'][1] - other.nudge_controller['w'][1])
        update_dist = np.abs(self.update_controller['w'][1] - other.update_controller['w'][1])

        dist = (nudge_dist + update_dist)/2

        threshold = 2
        return (dist<=threshold).all()

    def dominatesAll(self, other):
        # used for printing generation summary
        dominates = True
        for index in range(len(self.fitnesses)):
            dominates = dominates and (self.fitnesses[index] > other.fitnesses[index])
        return dominates

    def evaluate(self):

        fabric = assembly(self.nudge_controller,
                          self.update_controller,
                          self.in1_loc,
                          self.in2_loc,
                          self.s_loc,
                          self.out_loc,
                          self.e_loc)
        results, stiffies = fabric.evaluate()
        self.fitnesses = [-1.0*np.sum(np.sort(results))]

        return self.fitnesses, stiffies, results

    def get_minimize_vals(self):
        return [self.age]

    def get_maximize_vals(self):
        return self.fitnesses

    def mutate(self, sigma=0.05):

        self.needs_eval = True
        type = random.random()
        # Mutate controllers
        if type < 0.8:
            for layer in range(4):

                if layer == 1:
                    if np.random.rand() < 0.2:
                        sigma_w = 0.03
                        random_nodes = np.random.choice(range(self.update_controller['w'][layer].shape[0]), 3, replace=False)
                        for node in random_nodes:
                            mutation_operator = np.random.normal(0.0, sigma_w, size=(1, self.update_controller['w'][layer].shape[1]))
                            self.update_controller['w'][layer][node, :] += mutation_operator.flatten()
                    else:
                        sigma_w = 0.01
                        mutation_operator = np.random.normal(0.0, sigma_w, size=self.update_controller['w'][layer].shape)
                        mask = np.random.choice([0, 1], size=self.update_controller['w'][layer].shape, p=[0.9, 0.1])
                        mutation_operator *= mask
                        # Add mutation
                        self.update_controller['w'][layer] += mutation_operator

                        # Re-orthogonalize:
                        #Q, _ = np.linalg.qr(self.update_controller['w'][layer])
                        #self.update_controller['w'][layer] = Q * 0.9
                else:
                    sigma_w = np.clip(0.15*(1./self.age), 0.05, 0.15)
                    mutation_operator = np.random.normal(0.0, sigma_w, size=self.update_controller['w'][layer].shape)
                    mask = np.random.choice([0, 1], size=self.update_controller['w'][layer].shape, p=[0.90, 0.1])
                    mutation_operator *= mask
                    # Add mutation
                    self.update_controller['w'][layer] += mutation_operator

                if layer > 0:
                    sigma_b = np.clip(0.15*(1./self.age), 0.05, 0.15)
                    p_mut_b = 0.1

                    for i in range(len(self.update_controller['b'][layer])):
                        if np.random.rand() < p_mut_b:
                            if np.random.rand() < 0.02:
                                self.update_controller['b'][layer][i] = np.random.uniform(-1.0, 1.0)
                            else:
                                self.update_controller['b'][layer][i] += np.random.normal(0.0, sigma_b)

                    self.update_controller['b'][layer] = np.clip(self.update_controller['b'][layer], -2, 2)

        # Change port location
        else:

            type2 = np.random.choice([1,2,3,4])
            not_options = [self.in1_loc, self.in2_loc, self.s_loc, self.out_loc]
            options = [l for l in range(self.N) if l not in not_options]
            new_location = np.random.choice(options)

            if type2 == 1:
                self.in1_loc = new_location
            elif type2 == 2:
                self.in2_loc = new_location
            elif type2 == 3:
                self.out_loc = new_location
            elif type2 == 4:
                self.s_loc = new_location
            elif type2 == 5:
                not_options = [self.in1_loc, self.in2_loc, self.s_loc, self.out_loc, self.e_loc[0], self.e_loc[1]]
                options = [l for l in range(self.N) if l not in not_options]
                random_pick = np.random.choice(options, 1, replace=False)
                replace_port = np.random.choice(range(2))
                self.e_loc[replace_port] = random_pick

        self.fitnesses = [0 for x in range(len(self.fitnesses))]

    def genomePrint(self):
        print(' [fitness: ' , end = '' )
        print(self.fitnesses , end = '' )

        print(' age: ', end = '' )
        print(str(self.age)+']', end = '' )

        print()

        print(self.in1_loc,
              self.in2_loc,
              self.out_loc)

        print(self.stiffies)
        print(self.results)
        print()

    def genomeShow(self):
        print("fitness is: ")
        print(self.fitnesses)

    def set_uuid(self):
        self.ID = uuid.uuid1()
        return self.ID


