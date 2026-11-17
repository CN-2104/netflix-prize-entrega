"""Verificações de leitura com arquivos sintéticos, sem redistribuir dados."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from netflix import dados


class LeituraTests(unittest.TestCase):
    def test_blocos_preservam_filme_nota_e_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a.txt', Path(tmp) / 'b.txt'
            a.write_bytes(b'1:\n10,5,1999-11-11\n11,2,1999-11-12\n')
            b.write_bytes(b'7:\n12,4,2000-01-01')
            t = dados._ler_bloco([a, b]).to_pandas()
        self.assertEqual(t['filme'].tolist(), [1, 1, 7])
        self.assertEqual(t['nota'].tolist(), [5, 2, 4])
        self.assertEqual(t['dia'].tolist(), [0, 1, 51])
        self.assertEqual(str(t['nota'].dtype), 'int8')
        self.assertEqual(dados.data_do_dia(51), np.datetime64('2000-01-01'))

    def test_titulos_com_virgula_e_ano_ausente(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(dados, 'RAW', Path(tmp)):
            (Path(tmp) / 'movie_titles.txt').write_text('1,2000,Hello, World\n2,NULL,Outro\n', encoding='latin-1')
            t = dados.ler_titulos()
        self.assertEqual(t['titulo'].tolist(), ['Hello, World', 'Outro'])
        self.assertTrue(t['ano'].isna().iloc[1])
