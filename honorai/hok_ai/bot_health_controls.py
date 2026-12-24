"""Per-agent input retry pacing; a sick emulator must not stop healthy agents."""
class InputBackoff:
    def __init__(self,enabled=False,failures=3,cooldown_s=15):
        self.enabled=enabled;self.threshold=failures;self.cooldown=cooldown_s;self.failures=0;self.until=0

    def blocked(self,now):return self.enabled and now<self.until

    def observe(self,result,now):
        if result.get('status')=='input_transport_error':
            self.failures+=1
            if self.enabled and self.failures>=self.threshold:self.until=now+self.cooldown
        elif result.get('executed'):self.failures=0;self.until=0

    def report(self,now):return {'enabled':self.enabled,'consecutive_failures':self.failures,
        'cooldown_remaining_s':max(0,self.until-now),'retry_requires_new_observation':True}
