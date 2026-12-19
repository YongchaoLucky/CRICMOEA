function Z = RankObjectives01(PopObj)
% RankObjectives01  Empirical mid-rank objective coordinates in (0,1).
%
% All objectives are assumed to be minimized.
% No min-max denominator, scale coefficient, or artificial epsilon is used.

    if isempty(PopObj)
        Z = zeros(size(PopObj));
        return;
    end
    if any(~isfinite(PopObj(:)))
        error('RankObjectives01:NonFiniteObjective','Objective values must be finite.');
    end

    [n,M] = size(PopObj);
    Z = zeros(n,M);

    for m = 1:M
        rank = LocalMidRank(PopObj(:,m));
        Z(:,m) = (rank - 0.5)./n;
    end
end

function rank = LocalMidRank(x)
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
        mid = (a+b)/2;
        rank(ord(a:b)) = mid;
        a = b + 1;
    end
end
