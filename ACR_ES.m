function [NextPopulation,Info] = ACR_ES(Population,NP,UseAnchors)
% ACR_ES
% Empirically calibrated weak-constraint auxiliary selection.
% Retain complete objective-space Pareto fronts. On the boundary front,
% select sparse global anchors and fill the remaining slots by convergence.
% Calibrated risk breaks ties in the selection criteria.

    % Global anchors are enabled by default and disabled in CRICMOEA-F.
    if nargin < 3 || isempty(UseAnchors)
        UseAnchors = true;
    end

    n = numel(Population);

    if NP < 1 || NP > n || NP ~= round(NP)
        error('ACR_ES:InvalidNP', ...
            'NP must be an integer in [1,numel(Population)].');
    end

    PopObj = Population.objs;
    PopCon = Population.cons;

    if isempty(PopCon)
        PopCon = zeros(n,0);
    end

    if size(PopObj,1) ~= n
        error('ACR_ES:InvalidPopulation', ...
            'Population.objs has an inconsistent size.');
    end
    if any(~isfinite(PopObj(:)))
        error('ACR_ES:NonFiniteObjective', ...
            'Objective values must be finite.');
    end
    if ~isempty(PopCon) && any(~isfinite(PopCon(:)))
        error('ACR_ES:NonFiniteConstraint', ...
            'Constraint values must be finite.');
    end

    %% 1. Empirical risk is weak side information only
    [Risk,~,Calib] = ACR_CalibrateRisk(PopCon,NP);

    %% 2. Parameter-free empirical objective coordinates
    Z = RankObjectives01(PopObj);

    %% 3. Convergence-based selection with optional sparse global anchors
    OriginalIndex = (1:n)';

    Selected = AuxiliaryConvergenceSelect( ...
        Z,Risk,NP,OriginalIndex,UseAnchors);

    NextPopulation = Population(Selected);

    Info.Risk           = Risk;
    Info.Z              = Z;
    Info.Selected       = Selected;
    Info.FeasibleRate   = Calib.FeasibleRate;
    Info.InfeasibleMass = Calib.InfeasibleMass;
    Info.MaxRisk        = Calib.MaxRisk;
end
