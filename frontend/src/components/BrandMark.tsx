interface BrandMarkProps {
  compact?: boolean;
}

export function BrandMark({ compact = false }: BrandMarkProps) {
  return (
    <div className="flex items-center gap-3 min-w-0">
      <div
        className="w-9 h-9 rounded-xl bg-[#4F46E5] flex items-center justify-center shrink-0 shadow-xs ring-1 ring-indigo-700/20"
        aria-hidden="true"
      >
        <svg viewBox="0 0 36 36" className="w-6 h-6" fill="none">
          <path
            d="M10 21.5C10 16.5 13.5 12.6 18 10.6C22.5 12.6 26 16.5 26 21.5V23H10V21.5Z"
            fill="white"
            fillOpacity="0.96"
          />
          <rect x="8.5" y="24.2" width="19" height="2.6" rx="1.3" fill="white" />
          <circle cx="18" cy="8.7" r="1.8" fill="#C7D2FE" />
          <path d="M18 13.8V19.2" stroke="#4F46E5" strokeWidth="1.9" strokeLinecap="round" />
          <path d="M15.4 16.4L18 13.8L20.6 16.4" stroke="#4F46E5" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <div className="min-w-0">
        <div className="font-display font-bold tracking-tight text-[#0F172A] text-[15px] leading-tight truncate">
          TiffinRocket
        </div>
        {!compact && (
          <div className="text-[10.5px] font-medium text-[#64748B] leading-snug mt-0.5">
            Customer Complaint Intelligence
          </div>
        )}
      </div>
    </div>
  );
}
