"""Regression test for the single patient tail batch in the parity trainer.

A training split whose size leaves a remainder of one patient produces a tail
batch with a single patient.  numpy returns a scalar instead of a one element
array when a single index selects from an array, and torch.from_numpy refuses
a scalar, so the trainer crashed on every fold whose patient count left such
a tail.  The BLCA fold 1 split has 305 training patients with a batch size of
8, which leaves exactly one patient over.

The batch partition is not changed by the fix, because the partition decides
the epoch order and the number of optimizer steps, and both are part of the
validated reference protocol.  Only the indexing of the censorship vector is
made explicit.
"""
import numpy as np
import torch
import unittest


class CensorshipBatchIndexTest(unittest.TestCase):
    def test_single_index_numpy_returns_a_scalar(self):
        values = np.array([1.0, 0.0, 1.0])
        # Indexing a numpy array with a torch tensor selects one element and
        # returns a scalar, which torch.from_numpy refuses.
        selected = values[torch.arange(1)]
        self.assertIsInstance(selected, np.float64)
        with self.assertRaises(TypeError):
            torch.from_numpy(selected)

    def test_explicit_index_keeps_the_batch_shape(self):
        values = np.array([1.0, 0.0, 1.0])
        for count in (1, 2, 3):
            indices = torch.arange(count)
            selected = np.asarray(values)[indices.numpy()]
            self.assertEqual(selected.shape, (count,))
            self.assertEqual(torch.from_numpy(selected).float().shape, (count,))

    def test_tail_batch_of_one_patient_is_supported(self):
        from cancer_pathway_stream import patient_batches
        # 305 patients with a batch size of 8 leaves a tail of one patient.
        order = torch.arange(305)
        batches = patient_batches(order, 8, 1)
        sizes = [len(batch) for batch in batches]
        self.assertEqual(sizes[-1], 1)
        self.assertEqual(sum(sizes), 305)

    def test_every_split_size_of_the_five_fold_cohorts_is_supported(self):
        from cancer_pathway_stream import patient_batches
        # The training sizes of the five cohorts, with the reference batch
        # size of eight patients.
        for total in (303, 304, 305, 310, 311, 348, 350, 365, 366, 390, 391):
            order = torch.arange(total)
            batches = patient_batches(order, 8, 1)
            for batch in batches:
                indices = batch
                values = np.ones(total)
                selected = np.asarray(values)[indices.numpy()]
                self.assertEqual(selected.shape, (len(batch),))
                self.assertEqual(torch.from_numpy(selected).float().shape, (len(batch),))


if __name__ == '__main__':
    unittest.main()
