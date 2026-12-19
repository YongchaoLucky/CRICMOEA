function [Risk,Tau,Info] = ACR_CalibrateRisk(PopCon,NP)
% ACR_CalibrateRisk
% Empirical rank calibration of constraint violations for weak-constraint auxiliary selection.
%
% Risk is retained as weak side information only. The auxiliary population
% does not use risk as a hard admission threshold or Pareto objective.
%
% Since empirical rank risk lies in [0,1], Tau = 1 is the natural upper
% endpoint of the risk scale rather than a tunable relaxation parameter.
% Hence every candidate is admissible to P2.

    n = size(PopCon,1);

    if n == 0
        error('ACR_CalibrateRisk:EmptyInput', ...
            'Population cannot be empty.');
    end
    if NP < 1 || NP > n || NP ~= round(NP)
        error('ACR_CalibrateRisk:InvalidNP', ...
            'NP must be an integer in [1,n].');
    end
    if ~isempty(PopCon) && any(~isfinite(PopCon(:)))
        error('ACR_CalibrateRisk:NonFiniteConstraint', ...
            'Constraint values must be finite.');
    end

    if isempty(PopCon)
        Risk = zeros(n,1);
    else
        Violation = max(PopCon,0);
        L = size(Violation,2);
        R = zeros(n,L);

        for j = 1:L
            pos = Violation(:,j) > 0;
            m = nnz(pos);

            if m > 0
                ranks = LocalMidRank(Violation(pos,j));
                R(pos,j) = (ranks - 0.5)./m;
            end
        end

        Risk = max(R,[],2);
    end

    % Full admission on the bounded empirical-risk scale.
    Tau = 1;

    Info.FeasibleRate   = mean(Risk == 0);
    Info.InfeasibleMass = 1 - Info.FeasibleRate;
    Info.MaxRisk        = max(Risk);
    Info.Tau            = Tau;
end


function rank = LocalMidRank(x)
% Average rank for ties.

    x = x(:);
    n = numel(x);
    [xs,ord] = sort(x,'ascend');
    rank = zeros(n,1);

    a = 1;
    while a <= n
        b = a;
        while b < n && xs(b+1) == xs(a)
            b = b + 1;
        end
        rank(ord(a:b)) = (a+b)/2;
        a = b + 1;
    end
end
