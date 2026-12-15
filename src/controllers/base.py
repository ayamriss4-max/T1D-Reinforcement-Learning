"""Interface commune des contrôleurs de référence (Lot 3).

Pourquoi une interface et pas un héritage
-----------------------------------------
Les contrôleurs de référence servent de **plancher** aux agents RL. Ils doivent
être triviaux à brancher, à tester et à auditer : une fonction ``dose`` qui prend
des scalaires et rend une dose en unités. Pas d'état partagé avec le wrapper, pas
d'accès à la vérité terrain du simulateur — seulement ce qu'un dispositif
embarqué verrait : la CGM, l'annonce du patient, l'IOB estimée et l'horloge.

Unités (contrat strict, vérifié par tests)
------------------------------------------
* ``cgm_mgdl``   : mg/dL ;
* ``carbs_g``    : grammes de glucides **annoncés au pas courant** (0 si aucun
  repas n'est annoncé *maintenant*) ;
* ``dt_min``     : minutes écoulées depuis le pas précédent ;
* ``iob_u``      : unités d'insuline active estimées ;
* retour         : unités d'insuline à délivrer **sur ce pas**.

Un contrôleur qui renverrait une dose par heure, ou qui lirait l'état interne du
patient, casserait la comparaison avec les agents ; c'est pourquoi le contrat est
explicite et testé.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Controller(Protocol):
    """Contrat minimal d'un contrôleur de référence."""

    name: str

    def reset(self) -> None:
        """Remet le contrôleur dans son état initial (début d'épisode)."""
        ...

    def dose(
        self,
        cgm_mgdl: float,
        *,
        carbs_g: float = 0.0,
        dt_min: float = 5.0,
        iob_u: float = 0.0,
    ) -> float:
        """Dose d'insuline (U) à délivrer sur le pas courant."""
        ...
