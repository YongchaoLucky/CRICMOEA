function [NextPopulation,Info] = ACR_ES_NoConstraint(Population,NP)
% ACR_ES_NoConstraint
% Ablation B: remove weak constraint information from the auxiliary search.
%
% The objective-Pareto hierarchy, convergence priority, and sparse global
% anchors are all kept. Constraint information is completely ignored by
% setting the tie-breaking risk to zero for every candidate.

    n = numel(Population);
    if NP < 1 || NP > n || NP ~= round(NP)
        error('ACR_ES_NoConstraint:InvalidNP', ...
            'NP must be an integer in [1,numel(Population)].');
    end

    Z = RankObjectives01(Population.objs);
    Risk = zeros(n,1);
    OriginalIndex = (1:n)';

    Selected = AuxiliaryConvergenceSelect(Z,Risk,NP,OriginalIndex);
    NextPopulation = Population(Selected);

    Info.Risk     = Risk;
    Info.Z        = Z;
    Info.Selected = Selected;
end
