import numpy as np
import re
from collections import defaultdict
import math

class GeneFindingHMM:
    def __init__(self):
        # Define state groups - each state corresponds to a specific base
        self.NONCODING = ['N_A', 'N_T', 'N_G', 'N_C']
        self.START_CODON = ['S1_A', 'S1_T', 'S1_G', 'S1_C',  # Position 1 of start codon
                           'S2_A', 'S2_T', 'S2_G', 'S2_C',   # Position 2 of start codon
                           'S3_A', 'S3_T', 'S3_G', 'S3_C']   # Position 3 of start codon
        self.INTERNAL_CODON = ['I1_A', 'I1_T', 'I1_G', 'I1_C',  # Position 1 of internal codon
                              'I2_A', 'I2_T', 'I2_G', 'I2_C',   # Position 2 of internal codon
                              'I3_A', 'I3_T', 'I3_G', 'I3_C']   # Position 3 of internal codon
        self.STOP_CODON = ['E1_A', 'E1_T', 'E1_G', 'E1_C',   # Position 1 of stop codon
                          'E2_A', 'E2_T', 'E2_G', 'E2_C',    # Position 2 of stop codon
                          'E3_A', 'E3_T', 'E3_G', 'E3_C']    # Position 3 of stop codon
        
        self.START_STATE = 'START'
        self.END_STATE = 'END'
        
        # All states
        self.all_states = ([self.START_STATE] + self.NONCODING + self.START_CODON + 
                          self.INTERNAL_CODON + self.STOP_CODON + [self.END_STATE])
        
        # Create state to index mapping
        self.state_to_idx = {state: i for i, state in enumerate(self.all_states)}
        self.idx_to_state = {i: state for i, state in enumerate(self.all_states)}
        
        # Base to index mapping
        self.base_to_idx = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
        
        # Initialize transition matrix
        n_states = len(self.all_states)
        self.transition_counts = np.zeros((n_states, n_states))
        self.transition_probs = np.zeros((n_states, n_states))
        
    def get_state_for_base_and_position(self, base, state_type, position=0):
        """Get the appropriate state for a base given the context"""
        base_idx = self.base_to_idx[base]
        
        if state_type == 'NONCODING':
            return self.NONCODING[base_idx]
        elif state_type == 'START_CODON':
            return self.START_CODON[position * 4 + base_idx]
        elif state_type == 'INTERNAL_CODON':
            return self.INTERNAL_CODON[position * 4 + base_idx]
        elif state_type == 'STOP_CODON':
            return self.STOP_CODON[position * 4 + base_idx]
    
    def can_emit_base(self, state, base):
        """Check if a state can emit a specific base"""
        if state in [self.START_STATE, self.END_STATE]:
            return False
        return state.endswith('_' + base)
    
    def load_ecoli_sequence(self, filename='EColi.txt'):
        """Load the E. coli sequence and remove whitespace"""
        with open(filename, 'r') as f:
            sequence = f.read()
        # Remove all whitespace
        sequence = re.sub(r'\s', '', sequence)
        return sequence.upper()
    
    def parse_training_data(self, filename='train.seqs'):
        """Parse the training sequences file"""
        sequences = []
        with open(filename, 'r') as f:
            for line in f:
                parts = line.strip().split()
                start = int(parts[0])
                end = int(parts[1])
                
                # Parse gene coordinates
                genes = []
                gene_coords = ' '.join(parts[2:])
                # Find all bracketed coordinates
                matches = re.findall(r'\[(\d+),\s*(\d+)\]', gene_coords)
                for match in matches:
                    gene_start = int(match[0])
                    gene_end = int(match[1])
                    genes.append((gene_start, gene_end))
                
                sequences.append((start, end, genes))
        return sequences
    
    def get_state_sequence(self, sequence, genes, seq_start):
        """Generate the state sequence for a training sequence"""
        states = []
        seq_len = len(sequence)
        
        # Create annotation array: 0=noncoding, 1=gene
        annotation = [0] * seq_len
        gene_info = {}  # position -> (gene_idx, position_in_gene)
        
        for gene_idx, (gene_start, gene_end) in enumerate(genes):
            # Convert to 0-based indexing relative to sequence start
            rel_start = gene_start - seq_start
            rel_end = gene_end - seq_start
            
            if 0 <= rel_start < seq_len and 0 <= rel_end < seq_len:
                gene_length = rel_end - rel_start + 1
                for i in range(rel_start, min(rel_end + 1, seq_len)):
                    annotation[i] = 1
                    gene_info[i] = (gene_idx, i - rel_start, gene_length)
        
        # Generate states for each position
        for i, base in enumerate(sequence):
            if annotation[i] == 0:
                # Noncoding region
                state = self.get_state_for_base_and_position(base, 'NONCODING')
            else:
                # Gene region
                gene_idx, pos_in_gene, gene_length = gene_info[i]
                
                if pos_in_gene < 3:
                    # Start codon (first 3 positions)
                    state = self.get_state_for_base_and_position(base, 'START_CODON', pos_in_gene)
                elif pos_in_gene >= gene_length - 3:
                    # Stop codon (last 3 positions)
                    stop_pos = pos_in_gene - (gene_length - 3)
                    state = self.get_state_for_base_and_position(base, 'STOP_CODON', stop_pos)
                else:
                    # Internal codon
                    internal_pos = (pos_in_gene - 3) % 3
                    state = self.get_state_for_base_and_position(base, 'INTERNAL_CODON', internal_pos)
            
            states.append(state)
        
        return states
    
    def setup_allowed_transitions(self):
        """Set up the allowed transitions based on HMM architecture"""
        self.allowed_transitions = set()
        
        start_idx = self.state_to_idx[self.START_STATE]
        end_idx = self.state_to_idx[self.END_STATE]
        
        # Start state transitions to noncoding states
        for state in self.NONCODING:
            self.allowed_transitions.add((start_idx, self.state_to_idx[state]))
        
        # Within noncoding states
        for from_state in self.NONCODING:
            for to_state in self.NONCODING:
                self.allowed_transitions.add((self.state_to_idx[from_state], self.state_to_idx[to_state]))
        
        # Noncoding to start codon (first 4 states only)
        for from_state in self.NONCODING:
            for to_state in self.START_CODON[:4]:  # Only first position of start codon
                self.allowed_transitions.add((self.state_to_idx[from_state], self.state_to_idx[to_state]))
        
        # Within start codon (sequential)
        for i in range(len(self.START_CODON) - 4):
            for j in range(4):
                from_idx = i * 4 + j
                for k in range(4):
                    to_idx = (i + 1) * 4 + k
                    if from_idx < len(self.START_CODON) and to_idx < len(self.START_CODON):
                        self.allowed_transitions.add((self.state_to_idx[self.START_CODON[from_idx]], 
                                                    self.state_to_idx[self.START_CODON[to_idx]]))
        
        # Start codon to internal codon (last position of start to first position of internal)
        for from_state in self.START_CODON[8:]:  # Last position of start codon
            for to_state in self.INTERNAL_CODON[:4]:  # First position of internal codon
                self.allowed_transitions.add((self.state_to_idx[from_state], self.state_to_idx[to_state]))
        
        # Within internal codon (sequential and looping)
        for i in range(3):
            for j in range(4):
                from_idx = i * 4 + j
                for k in range(4):
                    to_idx = ((i + 1) % 3) * 4 + k
                    self.allowed_transitions.add((self.state_to_idx[self.INTERNAL_CODON[from_idx]], 
                                                self.state_to_idx[self.INTERNAL_CODON[to_idx]]))
        
        # Internal codon to stop codon (last position of internal to first position of stop)
        for from_state in self.INTERNAL_CODON[8:]:  # Last position of internal codon
            for to_state in self.STOP_CODON[:4]:  # First position of stop codon
                self.allowed_transitions.add((self.state_to_idx[from_state], self.state_to_idx[to_state]))
        
        # Within stop codon (sequential)
        for i in range(len(self.STOP_CODON) - 4):
            for j in range(4):
                from_idx = i * 4 + j
                for k in range(4):
                    to_idx = (i + 1) * 4 + k
                    if from_idx < len(self.STOP_CODON) and to_idx < len(self.STOP_CODON):
                        self.allowed_transitions.add((self.state_to_idx[self.STOP_CODON[from_idx]], 
                                                    self.state_to_idx[self.STOP_CODON[to_idx]]))
        
        # Stop codon to noncoding (last position of stop to noncoding)
        for from_state in self.STOP_CODON[8:]:  # Last position of stop codon
            for to_state in self.NONCODING:
                self.allowed_transitions.add((self.state_to_idx[from_state], self.state_to_idx[to_state]))
        
        # Noncoding to end state
        for state in self.NONCODING:
            self.allowed_transitions.add((self.state_to_idx[state], end_idx))
    
    def train(self, ecoli_sequence, training_data):
        """Train the HMM using the training data"""
        print("Training HMM...")
        
        # Set up allowed transitions
        self.setup_allowed_transitions()
        
        # Initialize with pseudocounts only for allowed transitions
        for from_idx, to_idx in self.allowed_transitions:
            self.transition_counts[from_idx, to_idx] = 1
        
        for seq_start, seq_end, genes in training_data:
            # Extract sequence (convert to 0-based indexing)
            sequence = ecoli_sequence[seq_start-1:seq_end]
            
            # Get state sequence
            states = self.get_state_sequence(sequence, genes, seq_start)
            
            # Add start state transition
            if states:
                start_idx = self.state_to_idx[self.START_STATE]
                first_state_idx = self.state_to_idx[states[0]]
                if (start_idx, first_state_idx) in self.allowed_transitions:
                    self.transition_counts[start_idx, first_state_idx] += 1
            
            # Count transitions
            for i in range(len(states) - 1):
                from_state_idx = self.state_to_idx[states[i]]
                to_state_idx = self.state_to_idx[states[i + 1]]
                if (from_state_idx, to_state_idx) in self.allowed_transitions:
                    self.transition_counts[from_state_idx, to_state_idx] += 1
            
            # Add end state transition
            if states:
                last_state_idx = self.state_to_idx[states[-1]]
                end_idx = self.state_to_idx[self.END_STATE]
                if (last_state_idx, end_idx) in self.allowed_transitions:
                    self.transition_counts[last_state_idx, end_idx] += 1
        
        # Convert counts to probabilities
        for i in range(len(self.all_states)):
            row_sum = np.sum(self.transition_counts[i, :])
            if row_sum > 0:
                self.transition_probs[i, :] = self.transition_counts[i, :] / row_sum
        
        print(f"Training completed. Total allowed transitions: {len(self.allowed_transitions)}")
    
    def viterbi(self, sequence):
        """Implement Viterbi algorithm for gene prediction"""
        n_states = len(self.all_states)
        seq_len = len(sequence)
        
        if seq_len == 0:
            return []
        
        # Initialize DP tables
        dp = np.full((n_states, seq_len), -np.inf)
        backtrack = np.zeros((n_states, seq_len), dtype=int)
        
        # Initialize first position
        start_idx = self.state_to_idx[self.START_STATE]
        for state in self.all_states[1:-1]:  # Exclude START and END
            state_idx = self.state_to_idx[state]
            if (self.can_emit_base(state, sequence[0]) and 
                self.transition_probs[start_idx, state_idx] > 0):
                dp[state_idx, 0] = math.log(self.transition_probs[start_idx, state_idx])
        
        # Fill DP table
        for pos in range(1, seq_len):
            base = sequence[pos]
            for curr_state in self.all_states[1:-1]:  # Exclude START and END
                curr_idx = self.state_to_idx[curr_state]
                
                # Check if current state can emit current base
                if self.can_emit_base(curr_state, base):
                    best_score = -np.inf
                    best_prev = -1
                    
                    for prev_state in self.all_states[1:-1]:  # Exclude START and END
                        prev_idx = self.state_to_idx[prev_state]
                        if (dp[prev_idx, pos - 1] != -np.inf and 
                            self.transition_probs[prev_idx, curr_idx] > 0):
                            score = dp[prev_idx, pos - 1] + math.log(self.transition_probs[prev_idx, curr_idx])
                            if score > best_score:
                                best_score = score
                                best_prev = prev_idx
                    
                    if best_prev != -1:
                        dp[curr_idx, pos] = best_score
                        backtrack[curr_idx, pos] = best_prev
        
        # Find best final state (must be able to transition to END)
        end_idx = self.state_to_idx[self.END_STATE]
        best_final_score = -np.inf
        best_final_state = -1
        
        for state in self.all_states[1:-1]:  # Exclude START and END
            state_idx = self.state_to_idx[state]
            if (dp[state_idx, seq_len - 1] != -np.inf and 
                self.transition_probs[state_idx, end_idx] > 0):
                score = dp[state_idx, seq_len - 1] + math.log(self.transition_probs[state_idx, end_idx])
                if score > best_final_score:
                    best_final_score = score
                    best_final_state = state_idx
        
        if best_final_state == -1:
            return []  # No valid path found
        
        # Backtrack to find the best path
        path = []
        curr_state = best_final_state
        for pos in range(seq_len - 1, -1, -1):
            path.append(self.idx_to_state[curr_state])
            if pos > 0:
                curr_state = backtrack[curr_state, pos]
        
        path.reverse()
        return path
    
    def extract_genes_from_path(self, path, seq_start):
        """Extract gene coordinates from Viterbi path"""
        genes = []
        in_gene = False
        gene_start = -1
        
        for i, state in enumerate(path):
            if state.startswith('S1_'):  # Start of start codon (position 1)
                if not in_gene:
                    in_gene = True
                    gene_start = i
            elif state.startswith('E3_') and in_gene:  # End of stop codon (position 3)
                gene_end = i
                # Convert to absolute coordinates (1-based)
                abs_start = seq_start + gene_start
                abs_end = seq_start + gene_end
                genes.append((abs_start, abs_end))
                in_gene = False
        
        return genes
    
    def predict_genes(self, ecoli_sequence, test_data):
        """Predict genes for test sequences"""
        predictions = []
        
        print(f"Predicting genes for {len(test_data)} test sequences...")
        for i, (seq_start, seq_end, _) in enumerate(test_data):
            if i % 10 == 0:
                print(f"Processing sequence {i+1}/{len(test_data)}")
            
            # Extract sequence
            sequence = ecoli_sequence[seq_start-1:seq_end]
            
            # Run Viterbi
            path = self.viterbi(sequence)
            
            # Extract genes
            genes = self.extract_genes_from_path(path, seq_start)
            
            predictions.append((seq_start, seq_end, genes))
        
        return predictions
    
    def calculate_accuracy(self, predictions, test_data):
        """Calculate accuracy metrics"""
        total_predicted = 0
        overlapping_predicted = 0
        total_predicted_length = 0
        total_overlap_length = 0
        
        predicted_set = set()
        truth_set = set()
        
        for (pred_start, pred_end, pred_genes), (true_start, true_end, true_genes) in zip(predictions, test_data):
            # Count predicted genes
            total_predicted += len(pred_genes)
            
            # Calculate predicted gene length and add to predicted set
            for gene_start, gene_end in pred_genes:
                total_predicted_length += gene_end - gene_start + 1
                predicted_set.update(range(gene_start, gene_end + 1))
            
            # Add true genes to truth set
            for gene_start, gene_end in true_genes:
                truth_set.update(range(gene_start, gene_end + 1))
            
            # Check overlaps
            for pred_gene in pred_genes:
                pred_start_pos, pred_end_pos = pred_gene
                has_overlap = False
                
                for true_gene in true_genes:
                    true_start_pos, true_end_pos = true_gene
                    
                    # Check for overlap
                    overlap_start = max(pred_start_pos, true_start_pos)
                    overlap_end = min(pred_end_pos, true_end_pos)
                    
                    if overlap_start <= overlap_end:
                        has_overlap = True
                        overlap_length = overlap_end - overlap_start + 1
                        total_overlap_length += overlap_length
                
                if has_overlap:
                    overlapping_predicted += 1
        
        # Calculate Jaccard index
        intersection = len(predicted_set & truth_set)
        union = len(predicted_set | truth_set)
        jaccard = intersection / union if union > 0 else 0
        
        return (total_predicted, overlapping_predicted, total_predicted_length, 
                total_overlap_length, jaccard)

def main():
    # Initialize HMM
    hmm = GeneFindingHMM()
    
    # Load data
    print("Loading E. coli sequence...")
    ecoli_sequence = hmm.load_ecoli_sequence()
    print(f"Loaded sequence of length: {len(ecoli_sequence)}")
    
    print("Loading training data...")
    training_data = hmm.parse_training_data('train.seqs.txt')
    print(f"Loaded {len(training_data)} training sequences")
    
    print("Loading test data...")
    test_data = hmm.parse_training_data('test.seqs.txt')
    print(f"Loaded {len(test_data)} test sequences")
    
    # Train the model
    hmm.train(ecoli_sequence, training_data)
    
    # Make predictions
    print("Making predictions...")
    predictions = hmm.predict_genes(ecoli_sequence, test_data)
    
    # Write predictions
    print("Writing predictions...")
    with open('predictions.txt', 'w') as f:
        for seq_start, seq_end, genes in predictions:
            line = f"{seq_start}    {seq_end}"
            for gene_start, gene_end in genes:
                line += f"     [{gene_start}, {gene_end}]"
            f.write(line + "\n")
    
    # Calculate and write accuracy
    print("Calculating accuracy...")
    accuracy_metrics = hmm.calculate_accuracy(predictions, test_data)
    
    with open('accuracy.txt', 'w') as f:
        f.write(f"{accuracy_metrics[0]}\n")  # Number of predicted genes
        f.write(f"{accuracy_metrics[1]}\n")  # Number with overlap
        f.write(f"{accuracy_metrics[2]}\n")  # Total predicted length
        f.write(f"{accuracy_metrics[3]}\n")  # Total overlap length
        f.write(f"{accuracy_metrics[4]:.6f}\n")  # Jaccard index
    
    print("Gene finding completed!")
    print(f"Predicted {accuracy_metrics[0]} genes")
    print(f"Genes with overlap: {accuracy_metrics[1]}")
    print(f"Jaccard index: {accuracy_metrics[4]:.6f}")

if __name__ == "__main__":
    main()
